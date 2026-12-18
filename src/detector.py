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
import time
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
import supervision as sv
from sklearn.cluster import KMeans
from ultralytics import YOLO

from estadisticas import track_stats
from unir_tracks import partir_por_color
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


def color_fiable(kmeans, cluster_to_role, feature, max_ratio=0.5):
    """Equipo (0/1) del color de este frame solo si se parece claramente más a uno que al otro.

    ratio = distancia al equipo más cercano / distancia al otro: cerca de 1 es un color a medio camino
    (camiseta movida, sombra, otro jugador delante). Devuelve None si no es fiable o no es de equipo.
    """
    d = np.linalg.norm(kmeans.cluster_centers_ - feature, axis=1)
    equipos = sorted((c for c, rol in cluster_to_role.items() if rol in (0, 1)), key=lambda c: cluster_to_role[c])
    c = int(d.argmin())
    if c not in equipos or len(equipos) < 2:
        return None
    d0, d1 = d[equipos[0]], d[equipos[1]]
    return cluster_to_role[c] if min(d0, d1) <= max_ratio * max(d0, d1) else None

TEAM_NAMES = {0: "equipo_0", 1: "equipo_1", OTHER: "otros"}


def no_jugadores(rows, roles, img_h, campo=None, min_borde=0.5, min_otros=0.3):
    """Tracks que no son jugadores aunque su color se parezca al de un equipo.

    - espectador en primer plano: la caja toca el borde inferior de la imagen (los pies quedan fuera)
      en al menos min_borde de sus apariciones;
    - árbitro u otro color: el color "otros" aparece en al menos min_otros de las apariciones con color
      (el voto por mayoría lo daba a un equipo cuando su camiseta se confunde a veces con una);
    - suplente o calentando en la banda: su posición mediana queda fuera de las líneas del campo.

    rows: filas del detector (frame, t, track, equipo, x1, y1, x2, y2, ..., campo_x, campo_y, ...).
    Devuelve {track_id: motivo}.
    """
    n, borde, con_color, otros = Counter(), Counter(), Counter(), Counter()
    dentro = defaultdict(list)  # metros hasta la línea más cercana (negativo = fuera del campo)
    for r, rol in zip(rows, roles):
        t = r[2]
        n[t] += 1
        borde[t] += r[7] >= img_h - 2
        if rol is not None:
            con_color[t] += 1
            otros[t] += rol == OTHER
        px, py = r[10], r[11]
        if campo is not None and np.isfinite(px) and np.isfinite(py):
            dentro[t].append(min(px, campo.largo - px, py, campo.ancho - py))
    motivos = {}
    for t in n:
        if borde[t] >= min_borde * n[t]:
            motivos[t] = "espectador (borde inferior)"
        elif con_color[t] and otros[t] >= min_otros * con_color[t]:
            motivos[t] = "color de otros"
        elif dentro[t] and np.median(dentro[t]) < 0:
            motivos[t] = "fuera de las líneas"
    return motivos


def cargar_modelo(path: str, motor: str, imgsz: int, video_wh):
    """YOLO con PyTorch o, si motor lo permite, exportado a OpenVINO (unas 2 veces más rápido en CPU a 1920 px).

    El modelo OpenVINO tiene un tamaño de entrada fijo, el del vídeo escalado a imgsz; se exporta una vez
    y se guarda junto al .pt (models/<nombre>_<alto>x<ancho>_openvino_model/).
    """
    if motor == "auto":
        try:
            import openvino  # noqa: F401
            motor = "openvino"
        except ImportError:
            motor = "pytorch"
    if motor == "pytorch" or not path.endswith(".pt"):
        return YOLO(path), "pytorch"
    w, h = video_wh
    escala = imgsz / max(w, h)
    hw = (int(np.ceil(h * escala / 32) * 32), int(np.ceil(w * escala / 32) * 32))
    destino = Path(path).with_name(f"{Path(path).stem}_{hw[0]}x{hw[1]}_openvino_model")
    if not destino.exists():
        print(f"Exportando {Path(path).name} a OpenVINO ({hw[1]}x{hw[0]}), solo la primera vez...")
        import shutil
        exportado = YOLO(path).export(format="openvino", imgsz=hw, half=False, verbose=False)
        shutil.move(exportado, destino)
    return YOLO(str(destino), task="detect"), "openvino"


class Cronometro:
    """Acumula el tiempo de cada etapa (vueltas): lap("x") suma el tiempo desde la vuelta anterior a "x"."""

    def __init__(self):
        self.t = defaultdict(float)
        self.last = time.perf_counter()

    def lap(self, etapa):
        now = time.perf_counter()
        self.t[etapa] += now - self.last
        self.last = now

    def resumen(self, n_frames, fps_video):
        total = sum(self.t.values())
        print(f"Tiempo total {total / 60:.1f} min para {n_frames} frames "
              f"({total / max(1, n_frames) * 1000:.0f} ms por frame procesado, {total / max(1e-9, n_frames / fps_video):.1f}x la duración del vídeo)")
        for k, v in sorted(self.t.items(), key=lambda kv: -kv[1]):
            print(f"  {k:24s} {v:7.1f} s  {v / total:5.1%}")
TEAM_COLORS_BGR = {0: (255, 191, 0), 1: (147, 20, 255), OTHER: (0, 215, 255)}  # mismos colores que la paleta del vídeo
def _vacio(v, nd=2):
    return "" if v is None or not np.isfinite(v) else _num(v, nd)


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

def save_tables(target, rows, frame_info, final_team, fps, ball_candidates=None, csv_dir=CSV_OUT, con_campo=False, paso=1):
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
            fila = [tid, TEAM_NAMES[final_team.get(tid, OTHER)], len(fr), min(fr), max(fr), _num(len(fr) * paso / fps)]
            if con_campo:
                dist, vm, vx = track_stats(positions[tid], fps, paso)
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
            # x_estab/y_estab: posición con el movimiento de la cámara descontado (coordenadas del primer
            # frame calibrado). Lo que está quieto en el mundo (focos, picas) queda quieto ahí.
            w.writerow(["frame", "tiempo_s", "x", "y", "ancho", "alto", "conf", "img_w", "img_h",
                        "x_estab", "y_estab", "campo_x_m", "campo_y_m"])
            for frame_i, t, cx, cy, bw, bh, bconf, iw, ih, ex, ey, mx, my in ball_candidates:
                w.writerow([frame_i, _num(t), _num(cx, 1), _num(cy, 1), _num(bw, 1), _num(bh, 1), _num(bconf, 3), iw, ih,
                            _vacio(ex, 1), _vacio(ey, 1), _vacio(mx), _vacio(my)])

    ball_rate = sum(fi[2] for fi in frame_info) / max(1, len(frame_info))

    if ball_candidates:
        print(f"Candidatas de balón: {len(ball_candidates)} (guardadas en {stem}_ball_candidates.csv)")
    print(f"Tablas guardadas: {stem}_detecciones.csv, {stem}_tracks.csv, {stem}_frames.csv")
    print(f"Tracks creados: {len(tracks)} | Balón detectado en {ball_rate:.0%} de los frames")


def main(source: str, target: str, model_name: str, conf: float, imgsz: int, max_seconds: float | None, sample_stride, n_clusters, ball_model_path=None, ball_conf=0.05, ball_imgsz=1920, start_seconds=0.0, csv_dir=CSV_OUT,
         calibracion=None, margen_campo=3.0, minimapa=True, lineas_campo=False, ball_stride=1,
         fps_proceso=30.0, motor="auto", ancho_salida=1920):
    # Un nombre sin carpeta ("salida.mp4") va a outputs/videos/; una ruta con carpeta se respeta
    if os.path.dirname(target) == "":
        target = str(VIDEOS_OUT / target)
    os.makedirs(os.path.dirname(os.path.abspath(target)), exist_ok=True)
    model = YOLO(model_name)
    info = sv.VideoInfo.from_video_path(source)
    start = int(info.fps * start_seconds)
    end = start + int(info.fps * max_seconds) if max_seconds else None
    total = (end if end else info.total_frames) - start
    # El balón ocupa pocos píxeles: se busca en una pasada propia a más resolución que los jugadores,
    # pero sin ampliar por encima del tamaño real del vídeo (no aporta detalle y cuesta tiempo)
    ball_imgsz = min(ball_imgsz, int(np.ceil(max(info.width, info.height) / 32) * 32))
    ball_detector, motor_balon = cargar_modelo(ball_model_path or model_name, motor, ball_imgsz, info.resolution_wh)
    ball_classes = None if ball_model_path else [SPORTS_BALL]
    # Procesar 1 de cada `paso` frames: a 60 fps, 30 bastan para seguir jugadores y balón y cuesta la mitad
    paso = max(1, round(info.fps / fps_proceso)) if fps_proceso else 1
    fps_ef = info.fps / paso
    # El vídeo anotado se escribe como mucho a ancho_salida px: escribir en 4K es lento y pesa mucho
    escala_salida = min(1.0, ancho_salida / info.width) if ancho_salida else 1.0
    out_wh = (int(info.width * escala_salida) // 2 * 2, int(info.height * escala_salida) // 2 * 2)
    info_salida = sv.VideoInfo(width=out_wh[0], height=out_wh[1], fps=fps_ef, total_frames=None)
    print(f"Procesando {fps_ef:.0f} de {info.fps:.0f} fps | balón con {motor_balon} a {ball_imgsz} px | vídeo de salida {out_wh[0]}x{out_wh[1]}")

    crono = Cronometro()
    print("Pasada 1/2: aprendiendo los colores de los equipos...")
    kmeans, cluster_to_role = fit_team_model(model, source, imgsz, conf, start, end, sample_stride, n_clusters)
    crono.lap("pasada 1 (colores)")

    seguidor = plano = campo = None
    if calibracion:
        campo, vistas = cargar_calibracion(calibracion)
        mascara = mascara_rotulos(source, start, end)
        crono.lap("máscara de rótulos")
        if mascara is not None and (mascara == 0).any():
            print(f"Rótulos fijos detectados ({(mascara == 0).mean():.0%} de la imagen): se ignoran para seguir la cámara")
        seguidor = SeguidorCamara(source, vistas, info.resolution_wh, mascara_fija=mascara)
        plano = PlanoCampo(campo, ancho_px=int(info.width * 0.28), fondo=(40, 110, 40))
        print(f"Calibración: campo {campo.largo} x {campo.ancho} m, {len(seguidor.claves)} vista(s) de referencia")
        crono.lap("carga de vistas calibradas")

    print("Pasada 2/2: tracking + asignación de equipos...")
    tracker = sv.ByteTrack(frame_rate=max(1, round(fps_ef)), lost_track_buffer=90, minimum_matching_threshold=0.8, track_activation_threshold=0.25)
    votes: dict[int, Counter] = defaultdict(Counter)

    palette = sv.ColorPalette.from_hex(["#00BFFF", "#FF1493", "#FFD700"])
    player_annotator = sv.EllipseAnnotator(color=palette, color_lookup=sv.ColorLookup.CLASS, thickness=1)
    label_annotator = sv.LabelAnnotator(color=palette, color_lookup=sv.ColorLookup.CLASS, text_position=sv.Position.BOTTOM_CENTER)
    ball_annotator = sv.TriangleAnnotator(base=20, height=17)

    rows = []
    rol_fila, color_fila = [], []  # por fila: color de este frame (para votar) y si es fiable (para partir tracks)
    frame_info = []
    ball_candidates = []  # Todas las candidatas a balón, para ball_trajectory.py
    H_ref = H_ref_inv = None  # homografía del primer frame calibrado (referencia para estabilizar)

    frames = sv.get_video_frames_generator(source, stride=paso, start=start, end=end)
    with sv.VideoSink(target, info_salida) as sink:
        crono.lap("otros")
        for i, frame in enumerate(frames):
            crono.lap("decodificar vídeo")
            result = model(frame, imgsz=imgsz, conf=conf, verbose=False)[0]
            detections = sv.Detections.from_ultralytics(result)
            crono.lap("detectar personas")

            players = detections[detections.class_id == PERSON]

            # Homografía de este frame y posición de cada persona en el campo (punto de los pies)
            H, estado, vista, fuera = None, "sin_calibrar", None, 0
            if seguidor:
                H = seguidor.actualizar(frame, players.xyxy)
                estado = seguidor.estado if H is not None else "sin_calibrar"
                vista = seguidor.vista
                crono.lap("seguir cámara")
            if H is not None and len(players):
                feet = proyectar(H, players.get_anchors_coordinates(sv.Position.BOTTOM_CENTER))
                dentro = (np.isfinite(feet).all(1)
                          & (feet[:, 0] >= -margen_campo) & (feet[:, 0] <= campo.largo + margen_campo)
                          & (feet[:, 1] >= -margen_campo) & (feet[:, 1] <= campo.ancho + margen_campo))
                fuera = int((~dentro).sum())
                players = players[dentro]  # público, banquillos... no son jugadores

            players = tracker.update_with_detections(players)
            crono.lap("tracking")
            players_m = (proyectar(H, players.get_anchors_coordinates(sv.Position.BOTTOM_CENTER))
                         if H is not None and len(players) else np.full((len(players), 2), np.nan))

            # Número de frame absoluto dentro del vídeo (coincide en todos los CSV aunque se use --start-seconds)
            frame_idx = start + i * paso
            t_s = frame_idx / info.fps

            if i % ball_stride == 0:
                ball_result = ball_detector(frame, imgsz=ball_imgsz, conf=ball_conf, classes=ball_classes, verbose=False)[0]
                ball = sv.Detections.from_ultralytics(ball_result)
            else:
                ball = sv.Detections.empty()
            crono.lap("detectar balón")
            # Guardar TODAS las candidatas para ball_trajectory.py, que elige la secuencia coherente
            if len(ball):
                centros = ball.get_anchors_coordinates(sv.Position.CENTER)
                if H is not None:
                    if H_ref is None:
                        H_ref_inv = np.linalg.inv(H)
                        H_ref = H
                    estab = proyectar(H_ref_inv @ H, centros)
                    suelo = proyectar(H, ball.get_anchors_coordinates(sv.Position.BOTTOM_CENTER))
                else:
                    estab = suelo = np.full((len(ball), 2), np.nan)
                for (bx1, by1, bx2, by2), bconf, (ex, ey), (mx, my) in zip(ball.xyxy, ball.confidence, estab, suelo):
                    ball_candidates.append((frame_idx, t_s, (bx1 + bx2) / 2, (by1 + by2) / 2, bx2 - bx1, by2 - by1, float(bconf),
                                            info.width, info.height, ex, ey, mx, my))
            if len(ball) > 1:
                ball = ball[[ball.confidence.argmax()]]  # Solo nos quedamos con la detección más confiable del balón


            teams, roles, colores = [], [], []
            for xyxy, track_id in zip(players.xyxy, players.tracker_id):
                feature = torso_feature(frame, xyxy)
                rol = color = None
                if feature is not None:
                    rol = cluster_to_role[int(kmeans.predict(feature.reshape(1, -1))[0])]
                    color = color_fiable(kmeans, cluster_to_role, feature)
                    votes[int(track_id)][rol] += 1
                roles.append(rol)
                colores.append(color)
                teams.append(votes[int(track_id)].most_common(1)[0][0] if votes[int(track_id)] else OTHER)

            players.class_id = np.array(teams, dtype=int)
            crono.lap("equipos (color)")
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
            for xyxy, track_id, team, (px, py), rol, color in zip(players.xyxy, players.tracker_id, teams, players_m, roles, colores):
                x1, y1, x2, y2 = (int(v) for v in xyxy)
                rows.append((frame_idx, t_s, int(track_id), team, x1, y1, x2, y2, bx, by, px, py, bmx, bmy))
                rol_fila.append(rol)
                color_fila.append(color)
            labels = [f"#{t} " + ("Otro" if team == OTHER else f"E{team}") for t, team in zip(players.tracker_id, teams)]

            crono.lap("otros")
            annotated = frame.copy()
            annotated = player_annotator.annotate(annotated, players)
            annotated = label_annotator.annotate(annotated, players, labels=labels)
            annotated = ball_annotator.annotate(annotated, ball)
            if H is not None:
                if lineas_campo:
                    dibujar_lineas_en_imagen(annotated, H, campo, (255, 0, 255), max(1, round(info.width / 1280)))
                if minimapa:
                    draw_minimap(annotated, plano, players_m, teams, ball_m, H)
            if escala_salida < 1:
                annotated = cv2.resize(annotated, out_wh, interpolation=cv2.INTER_AREA)
            crono.lap("dibujar")
            sink.write_frame(annotated)
            crono.lap("escribir vídeo")

            if i % 25 == 0:
                print(f"Frame {i * paso}/{total}")
    # El tracker a veces salta de un jugador a otro cercano del equipo rival: se parte el track donde
    # el color cambia de un equipo al otro de forma sostenida (0,25 s), y cada trozo vota su equipo.
    nuevos, n_cortes = partir_por_color([r[2] for r in rows], color_fila, max(3, round(0.25 * fps_ef)))
    rows = [(r[0], r[1], t) + r[3:] for r, t in zip(rows, nuevos)]
    votos_final = defaultdict(Counter)
    for t, rol in zip(nuevos, rol_fila):
        if rol is not None:
            votos_final[t][rol] += 1
    final_team = {tid: v.most_common(1)[0][0] for tid, v in votos_final.items()}
    print(f"Tracks partidos por cambio de color de camiseta: {n_cortes}")
    motivos = no_jugadores(rows, rol_fila, info.height, campo)
    for tid in motivos:
        final_team[tid] = OTHER
    if motivos:
        print("Tracks marcados como no-jugadores: " + ", ".join(f"{m} {n}" for m, n in Counter(motivos.values()).most_common()))
    save_tables(target, rows, frame_info, final_team, info.fps, ball_candidates, csv_dir, con_campo=seguidor is not None, paso=paso)
    if seguidor:
        # Une los trozos de track del mismo jugador (en metros): añade jugador_id y <nombre>_jugadores.csv
        from unir_tracks import procesar_csv
        procesar_csv(os.path.join(csv_dir, Path(target).stem + "_detecciones.csv"))
    if seguidor:
        estados = Counter(fi[3] for fi in frame_info)
        print("Homografía por frame: " + ", ".join(f"{k} {v / len(frame_info):.0%}" for k, v in estados.most_common()))
        usadas = Counter(fi[4] for fi in frame_info if fi[4] is not None)
        print("Vista de referencia usada: " + ", ".join(f"frame {k} {v / len(frame_info):.0%}" for k, v in usadas.most_common()))
        print(f"Personas descartadas por estar fuera del campo: {sum(fi[5] for fi in frame_info)} detecciones")
    final = Counter(final_team.values())
    print(f"Tracks por equipo (0/1 = equipos, 2 = otros): {dict(final)}")
    crono.lap("otros")
    crono.resumen(len(frame_info), fps_ef)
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
    parser.add_argument("--ball-conf", type=float, default=0.05, help="Umbral de confianza para las candidatas a balón (bajo: ball_trajectory.py filtra después)")
    parser.add_argument("--ball-imgsz", type=int, default=1920, help="Tamaño de inferencia para el balón (1920 va bien en 4K; 960 es 4 veces más rápido pero lo pierde)")
    parser.add_argument("--ball-stride", type=int, default=1, help="Buscar el balón 1 de cada N frames procesados")
    parser.add_argument("--fps-proceso", type=float, default=30.0, help="Frames por segundo a analizar (en vídeos de 50-60 fps se salta 1 de cada 2). 0 = todos")
    parser.add_argument("--motor", choices=["auto", "openvino", "pytorch"], default="auto", help="Motor para la pasada del balón (auto: OpenVINO si está instalado)")
    parser.add_argument("--ancho-salida", type=int, default=1920, help="Ancho máximo del vídeo anotado (0 = el del original)")
    parser.add_argument("--csv-dir", default=str(CSV_OUT), help="Carpeta donde guardar las tablas CSV")
    parser.add_argument("--calibracion", default=None, help="JSON de calibrar_campo.py: activa las coordenadas en metros")
    parser.add_argument("--margen-campo", type=float, default=3.0, help="Metros fuera de las líneas en los que una persona aún cuenta como jugador")
    parser.add_argument("--sin-minimapa", action="store_true", help="No dibujar el minimapa en el vídeo")
    parser.add_argument("--lineas-campo", action="store_true", help="Dibujar las líneas del campo proyectadas (para revisar la calibración)")
    args = parser.parse_args()

    main(args.source, args.target, args.model, args.conf, args.imgsz, args.max_seconds, args.sample_stride, args.clusters, args.ball_model, args.ball_conf, args.ball_imgsz, args.start_seconds, args.csv_dir,
         args.calibracion, args.margen_campo, not args.sin_minimapa, args.lineas_campo, args.ball_stride,
         args.fps_proceso, args.motor, args.ancho_salida)