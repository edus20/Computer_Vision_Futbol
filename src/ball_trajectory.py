"""Trayectoria del balón a partir de TODAS las candidatas de cada frame.

En vez de quedarse con la detección más confiable de cada frame (que en vídeo de poca calidad
suele ser un falso positivo), elige la secuencia de candidatas más coherente en el tiempo:

  1. Quita candidatas "estáticas" (focos, picas, marcas del campo...) que aparecen siempre en el mismo sitio.
     Si detector.py se ejecutó con --calibracion, el CSV trae posiciones "estabilizadas" (sin el
     movimiento de la cámara) y el filtro y la búsqueda funcionan aunque la cámara gire y haga zoom.
  2. Programación dinámica (tipo Viterbi): maximiza la confianza acumulada penalizando saltos
     mayores que la velocidad máxima plausible del balón. Un frame puede quedarse sin balón.
  3. Descarta tramos cortos o sin ninguna detección confiable (falsos positivos coherentes por casualidad).
  4. Interpola los huecos cortos dentro de cada tramo.

Entrada:  <salida>_ball_candidates.csv (lo genera detector.py)
Salida:   <salida>_ball_trajectory.csv  (frame;tiempo_s;x;y;conf;origen[;x_estab;y_estab][;campo_x_m;campo_y_m])

La trayectoria se guarda junto al CSV de candidatas (outputs/csv/) y el vídeo de revisión,
si se pide con un nombre sin carpeta, en outputs/videos/.

Uso (desde la raíz del proyecto):
    python src/ball_trajectory.py --candidates outputs/csv/salida_ball_candidates.csv
    python src/ball_trajectory.py --candidates outputs/csv/salida_ball_candidates.csv --video data/mi_video.mp4 --out-video trayectoria.mp4
"""
import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
VIDEOS_OUT = ROOT / "outputs" / "videos"


def parse_float(s: str) -> float:
    return float(s.replace(",", "."))


def num(x: float, nd: int = 2) -> str:
    return f"{x:.{nd}f}".replace(".", ",")


def read_candidates(path: str, usar_estab: bool = True, campo=(105.0, 68.0), margen: float = 3.0):
    """Devuelve ({frame: [(x, y, conf, x_img, y_img, en_campo, x_m, y_m), ...]}, fps, ancho de imagen, estabilizado).

    (x, y) son las coordenadas con las que se razona: las estabilizadas si el CSV las trae (y
    usar_estab), o las de la imagen si no. (x_img, y_img) son siempre las de la imagen, para dibujar.
    en_campo: True/False si su proyección al suelo cae dentro/fuera del campo, None si no hay calibración.
    (x_m, y_m): esa proyección en metros (None si no hay calibración).
    """
    cands = defaultdict(list)
    last_frame, last_t = 0, 0.0
    img_w = None
    n_estab = n_total = n_quietas = 0
    with open(path, newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f, delimiter=";"):
            frame, t = int(row["frame"]), parse_float(row["tiempo_s"])
            if frame > last_frame:  # el último frame da la estimación de fps menos afectada por el redondeo
                last_frame, last_t = frame, t
            xi, yi, conf = parse_float(row["x"]), parse_float(row["y"]), parse_float(row["conf"])
            if row.get("img_w"):
                img_w = int(row["img_w"])
            n_total += 1
            en_campo = xm = ym = None
            if row.get("x_estab"):  # hay homografía en este frame
                mx, my = row.get("campo_x_m"), row.get("campo_y_m")
                if mx and my:
                    xm, ym = parse_float(mx), parse_float(my)
                en_campo = bool(xm is not None and -margen <= xm <= campo[0] + margen
                                and -margen <= ym <= campo[1] + margen)
            # Pistas de detector.py: algo quieto en el mundo y fuera del campo es una farola, no el balón (parado
            # en el césped sí puede serlo). Sobre un cuerpo o fuera del campo (en el aire) es menos probable.
            if row.get("quieta") == "1" and en_campo is False:
                n_quietas += 1
                continue
            if row.get("en_cuerpo") == "1":
                conf *= 0.3
            elif en_campo is False:
                conf *= 0.6
            if usar_estab and row.get("x_estab"):
                n_estab += 1
                cands[frame].append((parse_float(row["x_estab"]), parse_float(row["y_estab"]), conf, xi, yi, en_campo, xm, ym))
            elif not usar_estab or "x_estab" not in row:
                cands[frame].append((xi, yi, conf, xi, yi, en_campo, xm, ym))
            # con columna x_estab pero vacía: frame sin homografía, no se puede comparar con el resto
    if n_quietas:
        print(f"Farolas y otros objetos quietos fuera del campo: {n_quietas} candidatas descartadas")
    fps = last_frame / last_t if last_frame > 0 and last_t > 0 else None
    return cands, fps, img_w, n_estab > 0 and n_estab >= 0.5 * n_total


def remove_static(cands, n_frames: int, static_frames: int, cell: int = 8, frac: float = 0.25, paso: int = 1, ventana: int = 7200):
    """Quita candidatas que aparecen en el mismo lugar durante muchísimos frames (no es el balón).

    Se cuenta solo en los `ventana` frames de alrededor: en un partido entero el balón pasa muchas veces por
    el mismo sitio, y contando sobre todo el vídeo se borraría el balón de verdad.
    paso: el detector analizó 1 de cada `paso` frames; los umbrales se cuentan en frames analizados.
    """
    threshold = max(3, min(static_frames, int(frac * min(n_frames, ventana))) // paso)
    por_celda = defaultdict(set)  # una celda cuenta una vez por frame, aunque tenga varias candidatas
    for f, frame_cands in cands.items():
        for cd in frame_cands:
            por_celda[int(cd[0] // cell), int(cd[1] // cell)].add(f)
    quietas = {}  # celda -> frames en los que esa celda y sus vecinas están "llenas"
    for c, frames in por_celda.items():
        vecinas = [por_celda[v] for dx in (-1, 0, 1) for dy in (-1, 0, 1) if (v := (c[0] + dx, c[1] + dy)) in por_celda]
        if sum(map(len, vecinas)) < threshold:
            continue
        todos, propios = np.sort(np.concatenate([list(v) for v in vecinas])), np.array(sorted(frames))
        cuenta = np.searchsorted(todos, propios + ventana // 2, "right") - np.searchsorted(todos, propios - ventana // 2)
        if (cuenta >= threshold).any():
            quietas[c] = set(propios[cuenta >= threshold].tolist())
    cleaned, removed = {}, 0
    for frame, frame_cands in cands.items():
        keep = [cd for cd in frame_cands if frame not in quietas.get((int(cd[0] // cell), int(cd[1] // cell)), ())]
        removed += len(frame_cands) - len(keep)
        if keep:
            cleaned[frame] = keep
    centers = sorted((c[0] * cell + cell // 2, c[1] * cell + cell // 2) for c in quietas)
    return cleaned, removed, centers


def remove_fixed_lights(cands, fps: float, radio: float, ventana_s: float = 1.0, frac: float = 0.6, paso: int = 1):
    """Quita luces y objetos lejanos: casi quietos EN LA IMAGEN durante ~1 s y fuera del campo.

    Complementa a remove_static: los objetos muy lejanos (focos tras la valla, cerca del horizonte)
    tienen coordenadas estabilizadas poco fiables, porque un error pequeño de calibración se amplifica
    a esa distancia. Un balón parado (saque, falta) no se elimina: su proyección cae dentro del campo.
    """
    w = max(1, int(ventana_s * fps))
    quitar = set()
    for f, frame_cands in cands.items():
        for k, cd in enumerate(frame_cands):
            if cd[5] is not False:  # dentro del campo o sin calibración: no se toca
                continue
            vistos = sum(1 for g in range(f - w, f + w + 1)
                         if any(math.hypot(cd[3] - o[3], cd[4] - o[4]) <= radio for o in cands.get(g, ())))
            if vistos >= frac * (2 * w + 1) / paso:
                quitar.add((f, k))
    cleaned = {}
    for f, frame_cands in cands.items():
        keep = [cd for k, cd in enumerate(frame_cands) if (f, k) not in quitar]
        if keep:
            cleaned[f] = keep
    return cleaned, len(quitar)


def temporal_support(cands, vmax, look=5):
    """Candidatas con otra candidata compatible (alcanzable a velocidad <= vmax) en los siguientes frames."""
    supported = total = 0
    for f, frame_cands in cands.items():
        for x, y, *_ in frame_cands:
            total += 1
            if any(math.hypot(x - x2, y - y2) <= vmax * g
                   for g in range(1, look + 1) for x2, y2, *_ in cands.get(f + g, [])):
                supported += 1
    return supported, total


def select_path(cands, f0, f1, vmax, w_move, reset_cost, miss_cost, max_gap):
    """Programación dinámica. Nodo = (score, back, x, y, gap, conf, es_candidata, x_img, y_img).

    Cada frame tiene un nodo por candidata y un nodo "sin detección" que arrastra la última
    posición conocida (gap = frames transcurridos desde ella). Pasar de una posición a otra
    cuesta w_move*(d/alcance)^2, donde alcance = vmax*(gap+1); un salto imposible solo se
    permite como reinicio, con un coste fijo (reset_cost).
    """
    layers = []
    for f in range(f0, f1 + 1):
        prev = layers[-1] if layers else None
        layer = []

        for x, y, conf, xi, yi, *_ in cands.get(f, []):
            if prev is None:
                layer.append((conf, None, x, y, 0, conf, True, xi, yi))
                continue
            # Empezar un tramo nuevo: gratis si no se conoce la posición anterior del balón (se perdió
            # hace más de max_gap frames); si no, es un salto imposible y cuesta reset_cost.
            k_best = max(range(len(prev)), key=lambda k: prev[k][0])
            start = (prev[k_best][0] - reset_cost, k_best)
            no_pos = [k for k, p in enumerate(prev) if p[2] is None]
            if no_pos:
                k_free = max(no_pos, key=lambda k: prev[k][0])
                start = max(start, (prev[k_free][0], k_free))
            best = (start[0] + conf, start[1])
            for k, p in enumerate(prev):
                if p[2] is None:
                    continue
                reach = vmax * (p[4] + 1)
                d = math.hypot(x - p[2], y - p[3])
                if d > reach:
                    continue
                total = p[0] + conf - w_move * (d / reach) ** 2
                if total > best[0]:
                    best = (total, k)
            layer.append((best[0], best[1], x, y, 0, conf, True, xi, yi))

        # Nodo "sin detección": viene del mejor nodo anterior y arrastra su posición
        if prev is None:
            layer.append((0.0, None, None, None, 0, 0.0, False, None, None))
        else:
            k_best = max(range(len(prev)), key=lambda k: prev[k][0])
            p = prev[k_best]
            gap = 1 if p[6] else p[4] + 1
            x, y = (p[2], p[3]) if gap <= max_gap else (None, None)
            layer.append((p[0] - miss_cost, k_best, x, y, gap, 0.0, False, None, None))
        layers.append(layer)

    # Retroceso desde el mejor nodo final
    chosen = [None] * len(layers)
    k = max(range(len(layers[-1])), key=lambda i: layers[-1][i][0])
    for t in range(len(layers) - 1, -1, -1):
        node = layers[t][k]
        if node[6]:
            chosen[t] = (node[2], node[3], node[5], node[7], node[8])
        k = node[1]
        if k is None:
            break
    return chosen


def build_segments(chosen, f0, vmax, max_gap):
    """Agrupa los puntos elegidos en tramos continuos."""
    points = [(f0 + i, c) for i, c in enumerate(chosen) if c is not None]
    segments, current = [], []
    for frame, (x, y, conf, xi, yi) in points:
        if current:
            pf, (px, py, *_) = current[-1]
            gap = frame - pf
            if gap > max_gap or math.hypot(x - px, y - py) > vmax * gap:
                segments.append(current)
                current = []
        current.append((frame, (x, y, conf, xi, yi)))
    if current:
        segments.append(current)
    return segments


def interpolate(segment, interp_gap):
    """Devuelve {frame: (x_img, y_img, conf, origen, x, y)} rellenando huecos cortos linealmente."""
    out = {}
    for (fa, (xa, ya, ca, ia, ja)), (fb, (xb, yb, cb, ib, jb)) in zip(segment, segment[1:]):
        out[fa] = (ia, ja, ca, "detectado", xa, ya)
        gap = fb - fa
        if 1 < gap <= interp_gap:
            for g in range(1, gap):
                a = g / gap
                out[fa + g] = (ia + a * (ib - ia), ja + a * (jb - ja), 0.0, "interpolado",
                               xa + a * (xb - xa), ya + a * (yb - ya))
    fl, (xl, yl, cl, il, jl) = segment[-1]
    out[fl] = (il, jl, cl, "detectado", xl, yl)
    return out


def metros_trayectoria(traj, cands):
    """{frame: (x_m, y_m)} de la trayectoria: la proyección al suelo de cada candidata elegida y,
    en los frames interpolados, la interpolación lineal entre los detectados vecinos.

    Supone el balón en el suelo: si va por el aire la proyección se aleja de la cámara.
    """
    por_px = {(f, cd[3], cd[4]): cd[6:8] for f, v in cands.items() for cd in v if len(cd) > 7 and cd[6] is not None}
    out = {f: por_px[(f, v[0], v[1])] for f, v in traj.items()
           if v[3] == "detectado" and (f, v[0], v[1]) in por_px}
    conocidos = sorted(out)
    for f, v in traj.items():
        if f in out:
            continue
        i = np.searchsorted(conocidos, f)
        if 0 < i < len(conocidos):
            fa, fb = conocidos[i - 1], conocidos[i]
            if all(g in traj for g in range(fa, fb + 1)):  # mismo tramo, sin cortes
                a = (f - fa) / (fb - fa)
                (xa, ya), (xb, yb) = out[fa], out[fb]
                out[f] = (xa + a * (xb - xa), ya + a * (yb - ya))
    return out


def render(video, out_video, f0, f1, cands, traj, fps, trail=20):
    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        raise SystemExit(f"No se pudo abrir el vídeo: {video} (revisa la ruta)")
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if f0 >= total:
        raise SystemExit(
            f"Las candidatas empiezan en el frame {f0}, pero el vídeo solo tiene {total} frames. "
            "Usa el mismo vídeo con el que ejecutaste detector.py (los frames del CSV son absolutos)."
        )
    cap.set(cv2.CAP_PROP_POS_FRAMES, f0)
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    writer = cv2.VideoWriter(out_video, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    if not writer.isOpened():
        raise SystemExit(f"No se pudo crear {out_video} (¿códec mp4v no disponible?)")
    written = 0
    for f in range(f0, f1 + 1):
        ok, frame = cap.read()
        if not ok:
            break
        for x, y in (cd[3:5] for cd in cands.get(f, [])):  # candidatas filtradas (en la imagen): puntos grises
            cv2.circle(frame, (int(x), int(y)), 3, (200, 200, 200), 1)
        pts = [traj[g] for g in range(f - trail, f + 1) if g in traj]
        for a, b in zip(pts, pts[1:]):
            cv2.line(frame, (int(a[0]), int(a[1])), (int(b[0]), int(b[1])), (0, 255, 255), 1)
        if f in traj:
            x, y, _, origin = traj[f][:4]
            color = (0, 255, 0) if origin == "detectado" else (0, 200, 255)
            cv2.circle(frame, (int(x), int(y)), 9, color, 2)
        writer.write(frame)
        written += 1
    writer.release()
    cap.release()
    return written


def main(args):
    dims = (105.0, 68.0)
    if args.calibracion:
        from campo import cargar_calibracion
        c = cargar_calibracion(args.calibracion, avisar=False)[0]
        dims = (c.largo, c.ancho)
    raw, fps_est, img_w, estab = read_candidates(args.candidates, usar_estab=not args.sin_estab, campo=dims)
    if not raw:
        raise SystemExit("El CSV no tiene candidatas.")
    fps = args.fps or fps_est or 30.0
    # Parámetros por defecto escalados a la resolución y los fps del vídeo (calibrados en 854 px a 30 fps)
    k_fps = fps / 30.0
    if args.vmax is None:
        args.vmax = (0.035 * img_w if img_w else 30.0) / k_fps
    for nombre, base in (("max_gap", 15), ("interp_gap", 10), ("min_points", 5)):
        if getattr(args, nombre) is None:
            setattr(args, nombre, max(1, round(base * k_fps)))
    static_frames = args.static_frames if args.static_frames is not None else int(10 * fps)
    cell = max(8, int(img_w / 100)) if img_w else 8
    print(f"Coordenadas: {'estabilizadas (cámara descontada)' if estab else 'de la imagen'} | vmax {args.vmax:.0f} px/frame"
          f" | huecos hasta {args.max_gap} frames")
    f0, f1 = min(raw), max(raw)
    n_frames = f1 - f0 + 1
    n_raw = sum(len(v) for v in raw.values())

    # Línea base: la mejor candidata de cada frame con conf >= base_conf
    baseline_frames = sum(1 for v in raw.values() if max(cd[2] for cd in v) >= args.baseline_conf)

    # Paso entre frames analizados (el detector puede saltarse frames con --fps-proceso)
    difs = np.diff(sorted(raw))
    paso = int(np.bincount(difs[difs > 0]).argmax()) if len(difs) and (difs > 0).any() else 1
    if paso > 1:
        print(f"El detector analizó 1 de cada {paso} frames")
    cands, removed, static_centers = remove_static(raw, n_frames, static_frames, cell=cell, paso=paso, ventana=int(120 * fps))
    luces = 0
    if not args.sin_estab:
        cands, luces = remove_fixed_lights(cands, fps, radio=0.006 * (img_w or 854), paso=paso)
        print(f"Luces/objetos fijos fuera del campo eliminados: {luces} candidatas")
    confs = sorted(cd[2] for v in cands.values() for cd in v)
    if confs:
        sup, tot = temporal_support(cands, args.vmax)
        print(f"Candidatas tras el filtro: {tot} | confianza mediana {confs[len(confs) // 2]:.2f}, "
              f"p90 {confs[int(0.9 * (len(confs) - 1))]:.2f} | frames con alguna candidata: {len(cands) / n_frames:.0%}")
        print(f"Con soporte temporal (otra candidata compatible en los 5 frames siguientes): {sup / tot:.0%}"
              " (si es muy bajo, casi todo son detecciones aisladas = ruido)")
    chosen = select_path(cands, f0, f1, args.vmax, args.w_move, args.reset_cost, args.miss_cost, args.max_gap)
    segments = build_segments(chosen, f0, args.vmax, args.max_gap)

    kept, dropped_points = [], 0
    for seg in segments:
        if len(seg) >= args.min_points and max(p[1][2] for p in seg) >= args.min_peak:
            kept.append(seg)
        else:
            dropped_points += len(seg)

    traj = {}
    for seg in kept:
        traj.update(interpolate(seg, args.interp_gap))

    cand_path = Path(args.candidates)
    stem = cand_path.stem
    if stem.endswith("_ball_candidates"):
        stem = stem[: -len("_ball_candidates")] + "_ball_trajectory"
    else:
        stem += "_trayectoria"
    out_path = args.out or str(cand_path.with_name(stem + ".csv"))
    metros = metros_trayectoria(traj, cands)
    con_m = bool(metros)
    with open(out_path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f, delimiter=";")
        w.writerow(["frame", "tiempo_s", "x", "y", "conf", "origen"] + (["x_estab", "y_estab"] if estab else [])
                   + (["campo_x_m", "campo_y_m"] if con_m else []))
        for frame in sorted(traj):
            x, y, conf, origin, xe, ye = traj[frame]
            m = metros.get(frame)
            w.writerow([frame, num(frame / fps), num(x, 1), num(y, 1), num(conf, 3), origin]
                       + ([num(xe, 1), num(ye, 1)] if estab else [])
                       + (([num(m[0]), num(m[1])] if m else ["", ""]) if con_m else []))

    detected = sum(1 for v in traj.values() if v[3] == "detectado")
    lens = sorted(len(s) for s in kept)
    print(f"Frames analizados: {n_frames} ({n_frames / fps:.1f} s a {fps:.1f} fps) | candidatas: {n_raw}")
    shown = ", ".join(f"({x},{y})" for x, y in static_centers[:6])
    print(f"Candidatas estáticas eliminadas: {removed} ({len(static_centers)} celdas; centros aprox. en px: {shown or '-'})")
    print(f"Línea base (mejor candidata por frame, conf >= {args.baseline_conf}): {baseline_frames / n_frames:.0%} de los frames")
    print(f"Trayectoria: {len(traj) / n_frames:.0%} de los frames con posición "
          f"({detected} detectados + {len(traj) - detected} interpolados)")
    print(f"Tramos: {len(kept)} conservados"
          + (f" (longitud mediana {lens[len(lens) // 2]} puntos)" if lens else "")
          + f" | {len(segments) - len(kept)} descartados ({dropped_points} puntos)")
    for seg in sorted(kept, key=len, reverse=True)[:3]:
        print(f"  tramo largo: {seg[0][0] / fps:.1f}-{seg[-1][0] / fps:.1f} s ({len(seg)} puntos)")
    print("Ojo: esto es cobertura, no precisión. Comprueba el vídeo (--video/--out-video) o compara con etiquetas manuales.")
    print(f"Guardado: {out_path}")

    if args.video and args.out_video:
        r0 = max(f0, int(args.render_from * fps)) if args.render_from is not None else f0
        r1 = min(f1, r0 + int(args.render_seconds * fps))
        out_video = args.out_video
        if Path(out_video).parent == Path("."):
            VIDEOS_OUT.mkdir(parents=True, exist_ok=True)
            out_video = str(VIDEOS_OUT / out_video)
        args.out_video = out_video
        written = render(args.video, args.out_video, r0, r1, cands, traj, fps)
        print(f"Vídeo de revisión: {args.out_video} ({written} frames; verde = detectado, naranja = interpolado, puntos grises = candidatas)")
        if written == 0:
            print("AVISO: no se escribió ningún frame. Comprueba que --video es el mismo vídeo que usaste en detector.py.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidates", required=True, help="CSV *_ball_candidates.csv generado por detector.py")
    ap.add_argument("--out", default=None)
    ap.add_argument("--fps", type=float, default=None)
    ap.add_argument("--vmax", type=float, default=None, help="Velocidad máxima plausible del balón (px/frame). Por defecto, según resolución y fps")
    ap.add_argument("--w-move", type=float, default=1.0, help="Peso de la penalización por movimiento")
    ap.add_argument("--reset-cost", type=float, default=1.0, help="Coste de empezar un tramo nuevo (salto imposible)")
    ap.add_argument("--miss-cost", type=float, default=0.0, help="Coste de un frame sin balón")
    ap.add_argument("--max-gap", type=int, default=None, help="Frames máximos sin detección dentro de un tramo (por defecto 0,5 s)")
    ap.add_argument("--interp-gap", type=int, default=None, help="Huecos de hasta N frames se interpolan (por defecto 0,33 s)")
    ap.add_argument("--min-points", type=int, default=None, help="Puntos mínimos para conservar un tramo (por defecto 5 a 30 fps)")
    ap.add_argument("--min-peak", type=float, default=0.15, help="Un tramo necesita al menos una detección con esta confianza")
    ap.add_argument("--static-frames", type=int, default=None, help="Candidatas en el mismo sitio durante N frames se consideran fijas (por defecto 10 s, o 1/4 del tramo si es más corto)")
    ap.add_argument("--calibracion", default=None, help="JSON de calibración, para las medidas del campo (por defecto 105 x 68 m)")
    ap.add_argument("--sin-estab", action="store_true", help="Ignorar las coordenadas estabilizadas (para comparar con el método anterior)")
    ap.add_argument("--baseline-conf", type=float, default=0.10, help="Umbral de la línea base (solo para comparar)")
    ap.add_argument("--video", default=None)
    ap.add_argument("--out-video", default=None)
    ap.add_argument("--render-from", type=float, default=None, help="Segundo del vídeo desde el que dibujar (por defecto, el inicio)")
    ap.add_argument("--render-seconds", type=float, default=30.0, help="Duración del vídeo de revisión")
    main(ap.parse_args())
