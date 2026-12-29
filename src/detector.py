"""Detección y seguimiento de jugadores y balón sobre un vídeo.

Tres pasos:
  1. Extracción (lenta): detectar personas y balón y seguir la cámara (extraccion.py). Se guarda en
     outputs/crudo/<nombre>.npz; si se repite el mismo tramo, se reutiliza.
  2. Seguimiento y equipos (segundos): seguimiento.py y equipos.py. Escribe las tablas en outputs/csv/.
  3. Vídeo anotado (opcional) en outputs/videos/, ya con el equipo definitivo de cada persona.

Con --calibracion (generada con calibrar_campo.py) además:
  - convierte la posición de cada jugador (sus pies) a metros sobre el campo,
  - descarta a las personas que quedan fuera del campo (público, banquillos),
  - calcula distancia recorrida y velocidades por track,
  - dibuja un minimapa cenital en el vídeo.

Uso (desde la raíz del proyecto):
    python src/detector.py --source data/mi_video.mp4 --target salida.mp4
    python src/detector.py --source data/mi_video.mp4 --target salida.mp4 --max-seconds 15 --sin-video
    python src/detector.py --source data/mi_video.mp4 --target salida.mp4 --calibracion data/mi_video_calibracion.json
"""
import argparse
import csv
import json
import os
import zlib
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
import supervision as sv

from campo import PlanoCampo, SeguidorCamara, cargar_calibracion, dibujar_lineas_en_imagen, mascara_rotulos, proyectar
from equipos import OTHER, TEAM_NAMES, ModeloEquipos, color_torsos, en_el_campo, equipo_por_track
from estadisticas import track_stats
from extraccion import crear_detector, en_hilo, extraer, leer_frames, muestrear_video
from seguimiento import seguir, tapadas
from unir_tracks import partir_por_color, procesar_csv

ROOT = Path(__file__).resolve().parent.parent
VIDEOS_OUT = ROOT / "outputs" / "videos"
CSV_OUT = ROOT / "outputs" / "csv"
CRUDO_OUT = ROOT / "outputs" / "crudo"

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
        cab = ["frame", "tiempo_s", "personas_seguidas", "equipo_0", "equipo_1", "otros", "balón_detectado"]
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
            # x_estab/y_estab: posición con el movimiento de la cámara descontado (coordenadas de
            # la vista central). Lo que está quieto en el mundo (focos, picas) queda quieto ahí.
            w.writerow(["frame", "tiempo_s", "x", "y", "ancho", "alto", "conf", "img_w", "img_h",
                        "x_estab", "y_estab", "campo_x_m", "campo_y_m", "quieta", "en_cuerpo"])
            for frame_i, t, cx, cy, bw, bh, bconf, iw, ih, ex, ey, mx, my, qu, cu in ball_candidates:
                w.writerow([frame_i, _num(t), _num(cx, 1), _num(cy, 1), _num(bw, 1), _num(bh, 1), _num(bconf, 3), iw, ih,
                            _vacio(ex, 1), _vacio(ey, 1), _vacio(mx), _vacio(my), int(qu), int(cu)])

    ball_rate = sum(fi[2] for fi in frame_info) / max(1, len(frame_info))

    if ball_candidates:
        print(f"Candidatas de balón: {len(ball_candidates)} (guardadas en {stem}_ball_candidates.csv)")
    print(f"Tablas guardadas: {stem}_detecciones.csv, {stem}_tracks.csv, {stem}_frames.csv")
    print(f"Tracks creados: {len(tracks)} | Balón detectado en {ball_rate:.0%} de los frames")


def visibilidad(H, campo, img_wh, nx=21, ny=17):
    """Fracción de frames en que la cámara ve cada zona del campo (rejilla ny x nx).

    La cámara nunca ve el campo entero: sin esto, un mapa de calor mostraría dónde apuntaba la cámara.
    """
    w, h = img_wh
    x, y = (np.arange(nx) + 0.5) * campo.largo / nx, (np.arange(ny) + 0.5) * campo.ancho / ny
    P = np.stack([*(v.ravel() for v in np.meshgrid(x, y)), np.ones(nx * ny)])
    cuenta = np.zeros(nx * ny)
    for M in H:
        if not np.isfinite(M).all():
            continue
        cerca = M @ (w / 2, h - 1, 1)  # un punto que seguro está delante de la cámara
        inv = np.linalg.inv(M)
        q = inv @ P
        delante = q[2] * (inv @ (cerca / cerca[2]))[2] > 0
        u, v = q[:2] / q[2]
        cuenta += delante & (u >= 0) & (u < w) & (v >= 0) & (v < h)
    return (cuenta / max(1, len(H))).reshape(ny, nx)


def vista_central(H, img_wh, cada=300):
    """Índice del frame con la vista desde la que las demás se ven menos deformadas (None sin homografías).

    El movimiento del balón se mide en las coordenadas de una sola vista. Si es la de un frame con la cámara muy
    girada, lo que pasa en el otro lado del campo se ve varias veces más grande y las velocidades no valen.
    """
    con_H = np.where(np.isfinite(H).all((1, 2)))[0]
    if not len(con_H):
        return None
    m = con_H[::max(1, min(cada, len(con_H) // 30))]
    c = np.array([img_wh[0] / 2, img_wh[1] / 2])

    def deformacion(r):
        M = np.linalg.inv(H[r]) @ H[m]
        o, dx, dy = (q[:, :2] / q[:, 2:] for q in (M @ (*(c + d), 1) for d in ((0, 0), (50, 0), (0, 50))))
        escala = np.maximum(np.hypot(*(dx - o).T), np.hypot(*(dy - o).T)) / 50
        return np.percentile(np.abs(np.log(np.maximum(escala, 1e-6))), 95)

    return int(min(m, key=deformacion))


def pistas_balon(d, fps, img_wh, ventana_s=1.5, radio=0.006, min_frac=0.35):
    """Dos pistas por candidata a balón: (quieta, en_cuerpo).

    quieta: está en el mismo punto del mundo en buena parte de los frames de alrededor. Cada candidata se
    lleva a los frames vecinos con las homografías, así una farola se reconoce aunque la cámara gire
    (al girar, la homografía entre dos frames vale también para lo que no está en el suelo).
    en_cuerpo: cae sobre el tronco o la cabeza de alguien (caras, guantes, dorsales).
    """
    w, h = img_wh
    n, H, b = len(d["frame"]), d["H"], d["balon"]
    c = np.stack([(b[:, 0] + b[:, 2]) / 2, (b[:, 1] + b[:, 3]) / 2], 1)
    lim = np.searchsorted(d["balon_i"], np.arange(n + 1))
    lp = np.searchsorted(d["persona_i"], np.arange(n + 1))
    paso = d["frame"][1] - d["frame"][0] if n > 1 else 1
    k = max(1, round(ventana_s * fps / paso))
    con_H = np.isfinite(H).all((1, 2))
    H_inv = np.array([np.linalg.inv(m) if ok else m for m, ok in zip(H, con_H)])
    quieta, en_cuerpo = np.zeros(len(b), bool), np.zeros(len(b), bool)
    for i in range(n):
        s = np.arange(lim[i], lim[i + 1])
        if not len(s):
            continue
        p = d["personas"][lp[i]:lp[i + 1]]
        p = p[p[:, 4] >= 0.4]
        for j in s:
            alto = p[:, 3] - p[:, 1]
            en_cuerpo[j] = ((p[:, 0] < c[j, 0]) & (c[j, 0] < p[:, 2]) & (p[:, 1] < c[j, 1]) & (c[j, 1] < p[:, 1] + 0.6 * alto)).any()
        if not con_H[i]:
            continue
        vistos, visibles = np.zeros(len(s)), np.zeros(len(s))
        for g in range(max(0, i - k), min(n, i + k + 1)):
            if g == i or not con_H[g]:
                continue
            q = proyectar(H_inv[g] @ H[i], c[s])
            with np.errstate(invalid="ignore"):
                visibles += (q[:, 0] > 0) & (q[:, 0] < w) & (q[:, 1] > 0) & (q[:, 1] < h)
            o = c[lim[g]:lim[g + 1]]
            if len(o):
                vistos += (np.hypot(*(q[:, None] - o[None]).transpose(2, 0, 1)) < radio * w).any(1)
        quieta[s] = (visibles >= 5) & (vistos >= min_frac * visibles)
    return quieta, en_cuerpo


def seguir_y_clasificar(d, modelo, fps, img_h, campo=None, margen_campo=3.0):
    """Tracks y equipos a partir de lo extraído. Devuelve (ids, equipo por track, motivos, metros, dentro)."""
    cajas, pi, H = d["personas"], d["persona_i"], d["H"]
    lim = np.searchsorted(pi, np.arange(len(H) + 1))
    metros = np.full((len(cajas), 2), np.nan)
    dentro, tapada = np.ones(len(cajas), bool), np.zeros(len(cajas), bool)
    for i in range(len(H)):
        s = slice(lim[i], lim[i + 1])
        c = cajas[s]
        if not len(c):
            continue
        tapada[s] = tapadas(c)
        if np.isfinite(H[i]).all():
            metros[s] = proyectar(H[i], np.stack([(c[:, 0] + c[:, 2]) / 2, c[:, 3]], 1))
            dentro[s] = en_el_campo(c, H[i], campo, margen_campo)

    color = color_torsos(d["torso"])
    roles, claros = modelo.clasificar(color)
    claros &= ~tapada  # si alguien lo tapa, el color puede ser el del otro
    color[tapada] = np.nan
    k = np.where(dentro)[0]
    ids = np.full(len(cajas), -1)
    ids[k] = seguir(d["frame"], pi[k], cajas[k], H, color[k], np.where(claros, roles, -1)[k], fps)
    # Red de seguridad: si aun así un track cambia de grupo de forma sostenida (0,2 s), se parte ahí
    paso = d["frame"][1] - d["frame"][0] if len(d["frame"]) > 1 else 1
    v = np.where(ids >= 0)[0]
    ids[v], n_cortes = partir_por_color(list(ids[v]), [int(roles[j]) if claros[j] else None for j in v],
                                        max(3, round(0.2 * fps / paso)))
    equipo, motivo = equipo_por_track(ids, roles, claros, cajas, metros, img_h, campo)
    print(f"Tracks: {len(equipo)} ({n_cortes} partidos por cambio de camiseta) | por grupo: "
          + ", ".join(f"{TEAM_NAMES[r]} {n}" for r, n in sorted(Counter(equipo.values()).items())))
    if motivo:
        print("Marcados como no-jugadores: " + ", ".join(f"{m} {n}" for m, n in Counter(motivo.values()).most_common()))
    return ids, equipo, motivo, metros, dentro


def render(source, target, d, ids, equipo, metros, balon, info, paso, ancho_salida, campo=None, minimapa=True, lineas_campo=False):
    """Vídeo anotado. Se escribe como mucho a ancho_salida px: en 4K es lento y pesa mucho."""
    escala = min(1.0, ancho_salida / info.width) if ancho_salida else 1.0
    wh = (int(info.width * escala) // 2 * 2, int(info.height * escala) // 2 * 2)
    palette = sv.ColorPalette.from_hex(["#00BFFF", "#FF1493", "#FFD700"])
    elipse = sv.EllipseAnnotator(color=palette, color_lookup=sv.ColorLookup.CLASS, thickness=2)
    etiqueta = sv.LabelAnnotator(color=palette, color_lookup=sv.ColorLookup.CLASS, text_position=sv.Position.BOTTOM_CENTER, text_scale=0.4, text_padding=3)
    triangulo = sv.TriangleAnnotator(base=16, height=14)
    plano = PlanoCampo(campo, ancho_px=int(wh[0] * 0.28), fondo=(40, 110, 40)) if campo and minimapa else None
    S_inv = np.diag([info.width / wh[0], info.height / wh[1], 1.0])  # del vídeo de salida al original
    f0, f1 = int(d["frame"][0]), int(d["frame"][-1])
    with sv.VideoSink(target, sv.VideoInfo(width=wh[0], height=wh[1], fps=info.fps / paso, total_frames=None)) as sink:
        for i, (_, frame) in enumerate(en_hilo(leer_frames(source, f0, f1 + 1, paso))):
            img = cv2.resize(frame, wh, interpolation=cv2.INTER_AREA) if escala < 1 else frame
            s = np.where((d["persona_i"] == i) & (ids >= 0))[0]
            eq = np.array([equipo[int(ids[j])] for j in s], int)
            if len(s):
                det = sv.Detections(xyxy=d["personas"][s, :4] * escala, class_id=eq, tracker_id=ids[s])
                img = etiqueta.annotate(elipse.annotate(img, det), det,
                                        labels=[f"{t} " + ("otro" if e == OTHER else f"E{e}") for t, e in zip(ids[s], eq)])
            b, bm = balon[i]
            if b is not None:
                img = triangulo.annotate(img, sv.Detections(xyxy=b[None, :4] * escala, class_id=np.array([2])))
            if np.isfinite(d["H"][i]).all() and campo:
                Hs = d["H"][i] @ S_inv
                if lineas_campo:
                    dibujar_lineas_en_imagen(img, Hs, campo, (255, 0, 255), 2)
                if plano:
                    draw_minimap(img, plano, metros[s], eq, bm, Hs)
            sink.write_frame(img)


def main(source: str, target: str, model_name: str, imgsz: int = 1920, max_seconds: float | None = None, n_clusters=4,
         ball_model_path=None, ball_conf=0.05, ball_imgsz=1920, start_seconds=0.0, csv_dir=CSV_OUT,
         calibracion=None, margen_campo=3.0, minimapa=True, lineas_campo=False,
         fps_proceso=30.0, motor="auto", dispositivo="auto", ancho_salida=1920, con_video=True):
    # Un nombre sin carpeta ("salida.mp4") va a outputs/videos/; una ruta con carpeta se respeta
    if os.path.dirname(target) == "":
        target = str(VIDEOS_OUT / target)
    os.makedirs(os.path.dirname(os.path.abspath(target)), exist_ok=True)
    stem = Path(target).stem
    info = sv.VideoInfo.from_video_path(source)
    start = int(info.fps * start_seconds)
    end = min(start + int(info.fps * max_seconds), info.total_frames) if max_seconds else info.total_frames
    # Procesar 1 de cada `paso` frames: a 60 fps, 30 bastan para seguir jugadores y balón y cuesta la mitad
    paso = max(1, round(info.fps / fps_proceso)) if fps_proceso else 1
    print(f"Tramo {start / info.fps:.0f}-{end / info.fps:.0f} s, analizando {info.fps / paso:.0f} de {info.fps:.0f} fps")

    detectar = crear_detector(model_name, ball_model_path, info.resolution_wh, imgsz, ball_conf, ball_imgsz, motor, dispositivo)
    modelo_clave = f"{Path(model_name).name}|{imgsz}"
    muestra = muestrear_video(detectar, source, modelo_clave)
    campo = vistas = seguidor = None
    if calibracion:
        campo, vistas = cargar_calibracion(calibracion)
        seguidor = SeguidorCamara(source, vistas, info.resolution_wh, mascara_fija=mascara_rotulos(muestra["grises"]))
        print(f"Calibración: campo {campo.largo:g} x {campo.ancho:g} m, {len(seguidor.claves)} vista(s) de referencia")
    modelo = ModeloEquipos(muestra, n_clusters, seguidor, campo)

    huella = Path(calibracion).read_text(encoding="utf-8") if calibracion else ""
    clave = f"{Path(source).name}|{modelo_clave}|{ball_model_path}|{ball_imgsz}|{ball_conf}|{zlib.crc32(huella.encode())}"
    d = extraer(source, CRUDO_OUT / f"{stem}.npz", detectar, start, end, paso, seguidor, clave)
    ids, equipo, _, metros, dentro = seguir_y_clasificar(d, modelo, info.fps, info.height, campo, margen_campo)

    # Balón: todas las candidatas para ball_trajectory.py, que elige la secuencia coherente. x_estab/y_estab
    # descuentan el movimiento de la cámara (coordenadas de la vista central)
    candidatas, balon = [], []
    quieta, en_cuerpo = pistas_balon(d, info.fps, info.resolution_wh)
    ref = vista_central(d["H"], info.resolution_wh)
    H_ref_inv = None if ref is None else np.linalg.inv(d["H"][ref])
    lim = np.searchsorted(d["balon_i"], np.arange(len(d["frame"]) + 1))
    for i, f in enumerate(d["frame"]):
        b, H = d["balon"][lim[i]:lim[i + 1]], d["H"][i]
        con_H = np.isfinite(H).all()
        if not len(b):
            balon.append((None, None))
            continue
        centros = np.stack([(b[:, 0] + b[:, 2]) / 2, (b[:, 1] + b[:, 3]) / 2], 1)
        estab = suelo = np.full((len(b), 2), np.nan)
        if con_H:
            estab = proyectar(H_ref_inv @ H, centros)
            suelo = proyectar(H, np.stack([centros[:, 0], b[:, 3]], 1))
        for (x1, y1, x2, y2, c), (cx, cy), (ex, ey), (mx, my), qu, cu in zip(
                b, centros, estab, suelo, quieta[lim[i]:lim[i + 1]], en_cuerpo[lim[i]:lim[i + 1]]):
            candidatas.append((int(f), f / info.fps, cx, cy, x2 - x1, y2 - y1, float(c), info.width, info.height, ex, ey, mx, my, qu, cu))
        mejor = int((b[:, 4] * np.where(quieta[lim[i]:lim[i + 1]] | en_cuerpo[lim[i]:lim[i + 1]], 0.1, 1)).argmax())
        balon.append((b[mejor], suelo[mejor] if con_H else None))

    rows = []
    for j in np.where(ids >= 0)[0]:
        i, f = d["persona_i"][j], int(d["frame"][d["persona_i"][j]])
        b, bm = balon[i]
        bx, by = ("", "") if b is None else (int((b[0] + b[2]) / 2), int((b[1] + b[3]) / 2))
        x1, y1, x2, y2 = (int(v) for v in d["personas"][j, :4])
        rows.append((f, f / info.fps, int(ids[j]), None, x1, y1, x2, y2, bx, by, *metros[j], *(bm if bm is not None else (None, None))))
    seguras = d["personas"][:, 4] >= 0.25
    fuera = np.bincount(d["persona_i"][~dentro & seguras], minlength=len(d["frame"]))
    frame_info = [(int(f), f / info.fps, balon[i][0] is not None, str(d["estado"][i]),
                   None if d["vista"][i] < 0 else int(d["vista"][i]), int(fuera[i])) for i, f in enumerate(d["frame"])]
    save_tables(target, rows, frame_info, equipo, info.fps, candidatas, csv_dir, con_campo=campo is not None, paso=paso)
    meta = {"video": Path(source).name, "inicio_s": start / info.fps, "fin_s": end / info.fps, "fps": info.fps, "paso": paso,
            "colores": modelo.colores, "campo": campo.to_dict() if campo else None,
            "visibilidad": visibilidad(d["H"], campo, info.resolution_wh).round(3).tolist() if campo else None}
    Path(csv_dir, f"{stem}_meta.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False), encoding="utf-8")
    if campo:
        # Une los trozos de track del mismo jugador (en metros): añade jugador_id y <nombre>_jugadores.csv
        procesar_csv(os.path.join(csv_dir, stem + "_detecciones.csv"))
        estados = Counter(fi[3] for fi in frame_info)
        print("Homografía por frame: " + ", ".join(f"{k} {v / len(frame_info):.0%}" for k, v in estados.most_common()))
    if con_video:
        print("Escribiendo el vídeo anotado...")
        render(source, target, d, ids, equipo, metros, balon, info, paso, ancho_salida, campo, minimapa, lineas_campo)
        print(f"Vídeo: {target}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True, help="Vídeo de entrada")
    parser.add_argument("--target", default="salida.mp4", help="Vídeo anotado de salida (sin carpeta: se guarda en outputs/videos/)")
    parser.add_argument("--model", default=str(ROOT / "models" / "yolo11n.pt"), help="Modelo YOLO (yolo11n.pt, yolo11s.pt...)")
    parser.add_argument("--imgsz", type=int, default=1920, help="Tamaño de inferencia para personas. Si coincide con --ball-imgsz, todo va en una sola pasada")
    parser.add_argument("--max-seconds", type=float, default=None, help="Procesar solo los primeros N segundos")
    parser.add_argument("--clusters", type=int, default=4, help="Grupos de color: 2 equipos + N-2 para árbitros, petos...")
    parser.add_argument("--start-seconds", type=float, default=0.0, help="Comenzar el procesamiento después de N segundos")
    parser.add_argument("--ball-model", default=None, help="Modelo propio para detectar el balón.")
    parser.add_argument("--ball-conf", type=float, default=0.05, help="Umbral de confianza para las candidatas a balón (bajo: ball_trajectory.py filtra después)")
    parser.add_argument("--ball-imgsz", type=int, default=1920, help="Tamaño de inferencia para el balón (1920 va bien en 4K; a 960 lo pierde)")
    parser.add_argument("--fps-proceso", type=float, default=30.0, help="Frames por segundo a analizar (en vídeos de 50-60 fps se salta 1 de cada 2). 0 = todos")
    parser.add_argument("--motor", choices=["auto", "openvino", "pytorch"], default="auto", help="Motor de detección (auto: OpenVINO si está instalado)")
    parser.add_argument("--dispositivo", choices=["auto", "cpu", "gpu"], default="auto", help="Dónde ejecutar OpenVINO (auto: la gráfica si la reconoce)")
    parser.add_argument("--sin-video", action="store_true", help="No escribir el vídeo anotado (más rápido): solo las tablas")
    parser.add_argument("--ancho-salida", type=int, default=1920, help="Ancho máximo del vídeo anotado (0 = el del original)")
    parser.add_argument("--csv-dir", default=str(CSV_OUT), help="Carpeta donde guardar las tablas CSV")
    parser.add_argument("--calibracion", default=None, help="JSON de calibrar_campo.py: activa las coordenadas en metros")
    parser.add_argument("--margen-campo", type=float, default=3.0, help="Metros fuera de las líneas en los que una persona aún cuenta como jugador")
    parser.add_argument("--sin-minimapa", action="store_true", help="No dibujar el minimapa en el vídeo")
    parser.add_argument("--lineas-campo", action="store_true", help="Dibujar las líneas del campo proyectadas (para revisar la calibración)")
    args = parser.parse_args()

    main(args.source, args.target, args.model, args.imgsz, args.max_seconds, args.clusters, args.ball_model, args.ball_conf,
         args.ball_imgsz, args.start_seconds, args.csv_dir, args.calibracion, args.margen_campo, not args.sin_minimapa,
         args.lineas_campo, args.fps_proceso, args.motor, args.dispositivo, args.ancho_salida, not args.sin_video)
