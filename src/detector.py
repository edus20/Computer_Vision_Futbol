"""Detección y tracking de jugadores y balón sobre un vídeo.

Por defecto el vídeo anotado se guarda en outputs/videos/ y las tablas en outputs/csv/.

Con --calibracion (generada con calibrar_campo.py) además:
  - convierte la posición de cada jugador (sus pies) a metros sobre el campo,
  - descarta a las personas que quedan fuera del campo (público, banquillos),
  - calcula distancia recorrida y velocidades por jugador,
  - dibuja un minimapa cenital en el vídeo.

Uso (desde la raíz del proyecto):
    python src/detector.py --source data/mi_video.mp4 --target salida.mp4
    python src/detector.py --source data/mi_video.mp4 --target salida.mp4 --max-seconds 15 --imgsz 1280
    python src/detector.py --source data/mi_video.mp4 --target salida.mp4 --calibracion data/mi_video_calibracion.json
"""
import argparse
import csv
import os
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
import supervision as sv
from sklearn.cluster import KMeans
from ultralytics import YOLO

from campo import PlanoCampo, SeguidorCamara, cargar_calibracion, dibujar_lineas_en_imagen, mascara_rotulos, proyectar

ROOT = Path(__file__).resolve().parent.parent
VIDEOS_OUT = ROOT / "outputs" / "videos"
CSV_OUT = ROOT / "outputs" / "csv"

# Clases del dataset COCO con el que vienen preentrenados los modelos YOLO
PERSON = 0
SPORTS_BALL = 32 
OTHER = 2 # Categoría para los grupos que no pertenezcan a ninguno de los dos equipos.

def torso_feature(frame: np.ndarray, xyxy) -> np.ndarray | None:
    """Color representativo (LAB) del torso de un jugador, ignorando el césped."""
    h_img, w_img = frame.shape[:2]
    x1, y1, x2, y2 = (int(v) for v in xyxy)
    w, h = x2 - x1, y2 - y1
    if w < 8 or h < 16:
        return None

    # Torso: zona central, entre el 15% y el 50% de la altura de la caja
    cx1 = max(0, x1 + int(0.25 * w))
    cx2 = min(w_img, x2 - int(0.25 * w))
    cy1 = max(0, y1 + int(0.15 * h))
    cy2 = min(h_img, y1 + int(0.50 * h))
    crop = frame[cy1:cy2, cx1:cx2]
    if crop.size == 0:
        return None
    
    # Quitar píxeles de césped (verde) para quedarnos con la camiseta.
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    grass = (hsv[..., 0] > 35) & (hsv[..., 0] < 85) & (hsv[..., 1] > 60)
    pixels = crop[~grass]
    if len(pixels) < 20:
        return None

    lab = cv2.cvtColor(pixels.reshape(-1, 1, 3), cv2.COLOR_BGR2LAB).reshape(-1, 3)
    return np.median(lab, axis=0)

def fit_team_model(model, source, imgsz, conf, start, end, sample_stride, n_clusters, max_samples=800) -> KMeans:
    """Pasada 1: recoge colores de torsos en frames muestreados y ajusta K-means."""
    features = []
    frames = sv.get_video_frames_generator(source, start=start, stride=sample_stride, end=end)
    for frame in frames:
        result = model(frame, imgsz=imgsz, conf=conf, verbose=False)[0]
        det = sv.Detections.from_ultralytics(result)
        for xyxy in det[det.class_id == PERSON].xyxy:
            f = torso_feature(frame, xyxy)
            if f is not None:
                features.append(f)
        if len(features) >= max_samples:
            break

    if len(features) < max(10, n_clusters * 3):
        raise RuntimeError("Muy pocos jugadores detectados para separar equipos. Prueba otro clip o --conf más bajo.")

    kmeans = KMeans(n_clusters=n_clusters, n_init=10, random_state=0).fit(np.array(features))

    sizes = Counter(kmeans.labels_)
    team_clusters = [c for c, _ in sizes.most_common(2)]
    cluster_to_role = {c: (team_clusters.index(c) if c in team_clusters else OTHER) for c in range(n_clusters)}

    print(f"K-means ajustado con {len(features)} muestras, {n_clusters} clusters")

    for c in range(n_clusters):
        role = "equipo" + str(cluster_to_role[c]) if cluster_to_role[c] != OTHER else "otros"
        print(f" cluster {c}: {sizes[c]} muestras -> {role}")
    return kmeans, cluster_to_role

TEAM_NAMES = {0: "equipo_0", 1: "equipo_1", OTHER: "otros"}
TEAM_COLORS_BGR = {0: (255, 191, 0), 1: (147, 20, 255), OTHER: (0, 215, 255)}  # mismos colores que la paleta del vídeo
VEL_MAX_MS = 11.0  # ~40 km/h: por encima es un error de proyección, no un sprint

def _vacio(v, nd=2):
    return "" if v is None or not np.isfinite(v) else _num(v, nd)


def track_stats(points, fps):
    """Distancia (m), velocidad media y máxima (km/h) de un track a partir de sus posiciones en el campo.

    points: lista de (frame, x_m, y_m). Se suaviza con una media móvil de ~0,5 s para quitar el
    temblor de las cajas, y se ignoran los saltos imposibles (errores de proyección).
    """
    pts = sorted(p for p in points if np.isfinite(p[1]) and np.isfinite(p[2]))
    if len(pts) < 3:
        return None, None, None
    f = np.array([p[0] for p in pts]); xy = np.array([p[1:] for p in pts])
    k = max(1, int(fps * 0.5))
    ker = np.ones(k) / k
    if len(xy) > k:
        pad = np.pad(xy, ((k // 2, k - 1 - k // 2), (0, 0)), mode="edge")
        xy = np.stack([np.convolve(pad[:, j], ker, mode="valid") for j in range(2)], 1)
    dt = np.diff(f) / fps
    d = np.hypot(*np.diff(xy, axis=0).T)
    ok = (dt > 0) & (dt <= 0.2) & (d / np.maximum(dt, 1e-9) <= VEL_MAX_MS)
    if not ok.any():
        return None, None, None
    dist = float(d[ok].sum())
    v_media = dist / float(dt[ok].sum()) * 3.6
    # velocidad máxima: percentil 95 de la velocidad en ventanas de ~1 s (robusta a picos)
    w = max(1, int(fps))
    vs = [np.hypot(*(xy[i + w] - xy[i])) / ((f[i + w] - f[i]) / fps) * 3.6
          for i in range(0, len(xy) - w) if (f[i + w] - f[i]) <= 1.5 * w]
    vs = [v for v in vs if v <= VEL_MAX_MS * 3.6]
    v_max = float(np.percentile(vs, 95)) if vs else None
    return dist, v_media, v_max


def draw_minimap(frame, plano: PlanoCampo, players_m, teams, ball_m, H, alpha=0.75):
    """Minimapa cenital en la esquina inferior derecha, con la zona que ve la cámara."""
    mini = plano.base.copy()
    h, w = frame.shape[:2]
    # zona del campo visible (borde de la imagen proyectado; se recorta lo que queda tras el horizonte)
    borde = np.vstack([np.stack([np.linspace(0, w - 1, 30), np.full(30, h - 1)], 1),
                       np.stack([np.full(30, w - 1), np.linspace(h - 1, 0, 30)], 1),
                       np.stack([np.linspace(w - 1, 0, 30), np.zeros(30)], 1),
                       np.stack([np.zeros(30), np.linspace(0, h - 1, 30)], 1)])
    vis = proyectar(H, borde)
    vis = np.clip(vis[np.isfinite(vis).all(1)], -plano.margen, [plano.campo.largo + plano.margen, plano.campo.ancho + plano.margen])
    if len(vis) > 2:
        cv2.polylines(mini, [np.int32(plano.a_px(vis))], True, (200, 200, 200), 1, cv2.LINE_AA)
    r = max(3, plano.size[0] // 110)  # tamaño de los puntos proporcional al minimapa
    for (x, y), t in zip(players_m, teams):
        if np.isfinite(x):
            c = tuple(np.int32(plano.a_px((x, y))))
            cv2.circle(mini, c, r, TEAM_COLORS_BGR[t], -1, cv2.LINE_AA)
            cv2.circle(mini, c, r, (0, 0, 0), max(1, r // 4), cv2.LINE_AA)
    if ball_m is not None and np.isfinite(ball_m).all():
        cv2.circle(mini, tuple(np.int32(plano.a_px(ball_m))), max(2, r * 2 // 3), (255, 255, 255), -1, cv2.LINE_AA)
    mh, mw = mini.shape[:2]
    y0, x0 = h - mh - 10, w - mw - 10
    roi = frame[y0:y0 + mh, x0:x0 + mw]
    frame[y0:y0 + mh, x0:x0 + mw] = cv2.addWeighted(mini, alpha, roi, 1 - alpha, 0)
    return frame


def _num(x, nd=2):
    return f"{x:.{nd}f}".replace(".", ",")

def save_tables(target, rows, frame_info, final_team, fps, ball_candidates=None, csv_dir=CSV_OUT, con_campo=False):
    os.makedirs(csv_dir, exist_ok=True)
    stem = os.path.join(csv_dir, Path(target).stem)

    with open(f"{stem}_detecciones.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f, delimiter=";")
        cab = ["frame", "tiempo_s", "track_id", "equipo", "x1", "y1", "x2", "y2", "balón_x", "balón_y"]
        if con_campo:
            cab += ["campo_x_m", "campo_y_m", "balón_campo_x_m", "balón_campo_y_m"]
        w.writerow(cab)
        for frame_i, t, tid, _, x1, y1, x2, y2, bx, by, px, py, bmx, bmy in rows:
            fila = [frame_i, _num(t), tid, TEAM_NAMES[final_team.get(tid, OTHER)], x1, y1, x2, y2, bx, by]
            if con_campo:
                fila += [_vacio(px), _vacio(py), _vacio(bmx), _vacio(bmy)]
            w.writerow(fila)

    tracks = defaultdict(list)
    positions = defaultdict(list)
    for r in rows:
        tracks[r[2]].append(r[0])
        positions[r[2]].append((r[0], r[10], r[11]))
    with open(f"{stem}_tracks.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f, delimiter=";")
        cab = ["track_id", "equipo", "frames_visto", "primer_frame", "último_frame", "duración_s"]
        if con_campo:
            cab += ["distancia_m", "velocidad_media_kmh", "velocidad_max_kmh"]
        w.writerow(cab)
        for tid, fr in sorted(tracks.items()):
            fila = [tid, TEAM_NAMES[final_team.get(tid, OTHER)], len(fr), min(fr), max(fr), _num(len(fr) / fps)]
            if con_campo:
                dist, vm, vx = track_stats(positions[tid], fps)
                fila += [_vacio(dist, 1), _vacio(vm, 1), _vacio(vx, 1)]
            w.writerow(fila)

    per_frame = defaultdict(Counter)
    for r in rows:
        per_frame[r[0]][final_team.get(r[2], OTHER)] += 1
    with open(f"{stem}_frames.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f, delimiter=";")
        cab = ["frame", "tiempo_s", "jugadores_detectados", "equipo_0", "equipo_1", "otros", "balón_detectado"]
        if con_campo:
            cab += ["homografía", "vista_referencia", "fuera_del_campo"]
        w.writerow(cab)
        for frame_i, t, ball_found, estado, vista, fuera in frame_info:
            c = per_frame[frame_i]
            fila = [frame_i, _num(t), sum(c.values()), c[0], c[1], c[OTHER], int(ball_found)]
            if con_campo:
                fila += [estado, "" if vista is None else vista, fuera]
            w.writerow(fila)

    if ball_candidates:
        with open(f"{stem}_ball_candidates.csv", "w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f, delimiter=";")
            w.writerow(["frame", "tiempo_s", "x", "y", "ancho", "alto", "conf"])
            for frame_i, t, cx, cy, bw, bh, bconf in ball_candidates:
                w.writerow([frame_i, _num(t), _num(cx, 1), _num(cy, 1), _num(bw, 1), _num(bh, 1), _num(bconf, 3)])

    ball_rate = sum(fi[2] for fi in frame_info) / max(1, len(frame_info))

    if ball_candidates:
        print(f"Candidatas de balón: {len(ball_candidates)} (guardadas en {stem}_ball_candidates.csv)")
    print(f"Tablas guardadas: {stem}_detecciones.csv, {stem}_tracks.csv, {stem}_frames.csv")
    print(f"Tracks creados: {len(tracks)} | Balón detectado en {ball_rate:.0%} de los frames")


def main(source: str, target: str, model_name: str, conf: float, imgsz: int, max_seconds: float | None, sample_stride, n_clusters, ball_model_path=None, ball_conf=0.10, ball_imgsz=1280, start_seconds=0.0, csv_dir=CSV_OUT,
         calibracion=None, margen_campo=3.0, minimapa=True, lineas_campo=False):
    # Un nombre sin carpeta ("salida.mp4") va a outputs/videos/; una ruta con carpeta se respeta
    if os.path.dirname(target) == "":
        target = str(VIDEOS_OUT / target)
    os.makedirs(os.path.dirname(os.path.abspath(target)), exist_ok=True)
    model = YOLO(model_name)
    ball_model = YOLO(ball_model_path) if ball_model_path else None
    info = sv.VideoInfo.from_video_path(source)
    start = int(info.fps * start_seconds)
    end = start + int(info.fps * max_seconds) if max_seconds else None
    total = (end if end else info.total_frames) - start

    print("Pasada 1/2: aprendiendo los colores de los equipos...")
    kmeans, cluster_to_role = fit_team_model(model, source, imgsz, conf, start, end, sample_stride, n_clusters)

    seguidor = plano = campo = None
    if calibracion:
        campo, vistas = cargar_calibracion(calibracion)
        mascara = mascara_rotulos(source, start, end)
        if mascara is not None and (mascara == 0).any():
            print(f"Rótulos fijos detectados ({(mascara == 0).mean():.0%} de la imagen): se ignoran para seguir la cámara")
        seguidor = SeguidorCamara(source, vistas, info.resolution_wh, mascara_fija=mascara)
        plano = PlanoCampo(campo, ancho_px=int(info.width * 0.28), fondo=(40, 110, 40))
        print(f"Calibración: campo {campo.largo} x {campo.ancho} m, {len(seguidor.claves)} vista(s) de referencia")

    print("Pasada 2/2: tracking + asignación de equipos...")
    tracker = sv.ByteTrack(frame_rate=int(info.fps), lost_track_buffer=90, minimum_matching_threshold=0.8, track_activation_threshold=0.25)
    votes: dict[int, Counter] = defaultdict(Counter)

    palette = sv.ColorPalette.from_hex(["#00BFFF", "#FF1493", "#FFD700"])
    player_annotator = sv.EllipseAnnotator(color=palette, color_lookup=sv.ColorLookup.CLASS, thickness=1)
    label_annotator = sv.LabelAnnotator(color=palette, color_lookup=sv.ColorLookup.CLASS, text_position=sv.Position.BOTTOM_CENTER)
    ball_annotator = sv.TriangleAnnotator(base=20, height=17)

    rows = []
    frame_info = []
    ball_candidates = []  # Lista para almacenar candidatas a balón si se desea guardar

    frames = sv.get_video_frames_generator(source, start=start, end=end)
    with sv.VideoSink(target, info) as sink:
        for i, frame in enumerate(frames):
            result = model(frame, imgsz=imgsz, conf=conf, verbose=False)[0]
            detections = sv.Detections.from_ultralytics(result)

            players = detections[detections.class_id == PERSON]

            # Homografía de este frame y posición de cada persona en el campo (punto de los pies)
            H, estado, vista, fuera = None, "sin_calibrar", None, 0
            if seguidor:
                H = seguidor.actualizar(frame, players.xyxy)
                estado = seguidor.estado if H is not None else "sin_calibrar"
                vista = seguidor.vista
            if H is not None and len(players):
                feet = proyectar(H, players.get_anchors_coordinates(sv.Position.BOTTOM_CENTER))
                dentro = (np.isfinite(feet).all(1)
                          & (feet[:, 0] >= -margen_campo) & (feet[:, 0] <= campo.largo + margen_campo)
                          & (feet[:, 1] >= -margen_campo) & (feet[:, 1] <= campo.ancho + margen_campo))
                fuera = int((~dentro).sum())
                players = players[dentro]  # público, banquillos... no son jugadores

            players = tracker.update_with_detections(players)
            players_m = (proyectar(H, players.get_anchors_coordinates(sv.Position.BOTTOM_CENTER))
                         if H is not None and len(players) else np.full((len(players), 2), np.nan))

            # Número de frame absoluto dentro del vídeo (coincide en todos los CSV aunque se use --start-seconds)
            frame_idx = start + i
            t_s = frame_idx / info.fps

            if ball_model:
                ball_result = ball_model(frame, imgsz=ball_imgsz, conf=ball_conf, verbose=False)[0]
                ball = sv.Detections.from_ultralytics(ball_result)
            else:
                ball = detections[detections.class_id == SPORTS_BALL]
            # Guardar TODAS las candidatas (de cualquiera de los dos modelos) para ball_trajectory.py
            for (bx1, by1, bx2, by2), bconf in zip(ball.xyxy, ball.confidence):
                ball_candidates.append((frame_idx, t_s, (bx1 + bx2) / 2, (by1 + by2) / 2, bx2 - bx1, by2 - by1, float(bconf)))
            if len(ball) > 1:
                ball = ball[[ball.confidence.argmax()]]  # Solo nos quedamos con la detección más confiable del balón


            teams = []
            for xyxy, track_id in zip(players.xyxy, players.tracker_id):
                feature = torso_feature(frame, xyxy)
                if feature is not None:
                    team = int(kmeans.predict(feature.reshape(1, -1))[0])
                    votes[int(track_id)][cluster_to_role[team]] += 1
                teams.append(votes[int(track_id)].most_common(1)[0][0] if votes[int(track_id)] else OTHER)

            players.class_id = np.array(teams, dtype=int)
            ball_m = None
            if len(ball):
                bx, by = (int(v) for v in ball.get_anchors_coordinates(sv.Position.CENTER)[0])
                if H is not None:
                    # Aproximado: supone el balón en el suelo (si va por el aire, la proyección se aleja)
                    ball_m = proyectar(H, ball.get_anchors_coordinates(sv.Position.BOTTOM_CENTER))[0]
            else:
                bx, by = "", ""
            bmx, bmy = (ball_m if ball_m is not None else (None, None))
            frame_info.append((frame_idx, t_s, len(ball) > 0, estado, vista, fuera))
            for xyxy, track_id, team, (px, py) in zip(players.xyxy, players.tracker_id, teams, players_m):
                x1, y1, x2, y2 = (int(v) for v in xyxy)
                rows.append((frame_idx, t_s, int(track_id), team, x1, y1, x2, y2, bx, by, px, py, bmx, bmy))
            labels = [f"#{t} " + ("Otro" if team == OTHER else f"E{team}") for t, team in zip(players.tracker_id, teams)]

            annotated = frame.copy()
            annotated = player_annotator.annotate(annotated, players)
            annotated = label_annotator.annotate(annotated, players, labels=labels)
            annotated = ball_annotator.annotate(annotated, ball)
            if H is not None:
                if lineas_campo:
                    dibujar_lineas_en_imagen(annotated, H, campo, (255, 0, 255), max(1, round(info.width / 1280)))
                if minimapa:
                    draw_minimap(annotated, plano, players_m, teams, ball_m, H)
            sink.write_frame(annotated)

            if i % 25 == 0:
                print(f"Frame {i}/{total}")
    final_team = {tid: v.most_common(1)[0][0] for tid, v in votes.items() if v}
    save_tables(target, rows, frame_info, final_team, info.fps, ball_candidates, csv_dir, con_campo=seguidor is not None)
    if seguidor:
        estados = Counter(fi[3] for fi in frame_info)
        print("Homografía por frame: " + ", ".join(f"{k} {v / len(frame_info):.0%}" for k, v in estados.most_common()))
        usadas = Counter(fi[4] for fi in frame_info if fi[4] is not None)
        print("Vista de referencia usada: " + ", ".join(f"frame {k} {v / len(frame_info):.0%}" for k, v in usadas.most_common()))
        print(f"Personas descartadas por estar fuera del campo: {sum(fi[5] for fi in frame_info)} detecciones")
    final = Counter(final_team.values())
    print(f"Tracks por equipo (0/1 = equipos, 2 = otros): {dict(final)}")
    print(f"Listo: {target}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True, help="Vídeo de entrada")
    parser.add_argument("--target", default="salida.mp4", help="Vídeo anotado de salida (sin carpeta: se guarda en outputs/videos/)")
    parser.add_argument("--model", default=str(ROOT / "models" / "yolo11n.pt"), help="Modelo YOLO (yolo11n.pt, yolo11s.pt...)")
    parser.add_argument("--conf", type=float, default=0.25, help="Umbral de confianza")
    parser.add_argument("--imgsz", type=int, default=960, help="Tamaño de inferencia; más alto ayuda con el balón")
    parser.add_argument("--max-seconds", type=float, default=None, help="Procesar solo los primeros N segundos")
    parser.add_argument("--sample-stride", type=int, default=15, help="1 de cada N frames para ajustar los colores")
    parser.add_argument("--clusters", type=int, default=3, help="Clusters de color: 2 equipos + N-2 para árbitros/porteros")
    parser.add_argument("--start-seconds", type=float, default=0.0, help="Comenzar el procesamiento después de N segundos")
    parser.add_argument("--ball-model", default=None, help="Modelo propio para detectar el balón.")
    parser.add_argument("--ball-conf", type=float, default=0.10, help="Umbral de confiaza del modelo de detección del balón.")
    parser.add_argument("--ball-imgsz", type=int, default=1280, help="Tamaño de inferencia del modelo de detección del balón.")
    parser.add_argument("--csv-dir", default=str(CSV_OUT), help="Carpeta donde guardar las tablas CSV")
    parser.add_argument("--calibracion", default=None, help="JSON de calibrar_campo.py: activa las coordenadas en metros")
    parser.add_argument("--margen-campo", type=float, default=3.0, help="Metros fuera de las líneas en los que una persona aún cuenta como jugador")
    parser.add_argument("--sin-minimapa", action="store_true", help="No dibujar el minimapa en el vídeo")
    parser.add_argument("--lineas-campo", action="store_true", help="Dibujar las líneas del campo proyectadas (para revisar la calibración)")
    args = parser.parse_args()

    main(args.source, args.target, args.model, args.conf, args.imgsz, args.max_seconds, args.sample_stride, args.clusters, args.ball_model, args.ball_conf, args.ball_imgsz, args.start_seconds, args.csv_dir,
         args.calibracion, args.margen_campo, not args.sin_minimapa, args.lineas_campo)