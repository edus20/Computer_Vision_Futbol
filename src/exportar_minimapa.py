"""Exporta un minimapa animado (GIF y MP4) a partir de las posiciones en metros de detector.py.

Solo dibuja el plano del campo y puntos de colores: no aparece ninguna persona reconocible,
así que es apto para compartir.

Uso (desde la raíz del proyecto):
    python src/exportar_minimapa.py --detecciones outputs/csv/prueba_detecciones.csv
    python src/exportar_minimapa.py --detecciones outputs/csv/prueba_detecciones.csv --fps 12 --ancho-px 900 --titulo "Mi partido"
"""
import argparse
import csv
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from campo import Campo, cargar_calibracion

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs" / "videos"

# BGR
COLORES = {"equipo_0": (235, 170, 40), "equipo_1": (60, 60, 230), "otros": (0, 215, 255)}
NOMBRES = {"equipo_0": "Equipo A", "equipo_1": "Equipo B", "otros": "Arbitro / otros"}


def leer(path):
    """{track: {"equipo": str, "pts": [(frame, x, y)]}} y fps estimados."""
    num = lambda s: float(s.replace(",", ".")) if s else np.nan
    tracks = defaultdict(lambda: {"equipo": "otros", "pts": []})
    frames_t = {}
    with open(path, encoding="utf-8-sig") as f:
        for r in csv.DictReader(f, delimiter=";"):
            if "campo_x_m" not in r:
                raise SystemExit("El CSV no tiene posiciones en metros: ejecuta detector.py con --calibracion")
            fr = int(r["frame"])
            frames_t[fr] = num(r["tiempo_s"])
            x, y = num(r["campo_x_m"]), num(r["campo_y_m"])
            if np.isfinite(x):
                t = tracks[int(r["track_id"])]
                t["equipo"] = r["equipo"]
                t["pts"].append((fr, x, y))
    fs = sorted(frames_t)
    fps = (fs[-1] - fs[0]) / (frames_t[fs[-1]] - frames_t[fs[0]]) if len(fs) > 1 else 30.0
    return tracks, fs[0], fs[-1], fps


def suavizar(pts, k):
    """Media móvil centrada de k frames sobre las posiciones de un track (quita el temblor de las cajas)."""
    pts = sorted(pts)
    f = np.array([p[0] for p in pts]); xy = np.array([p[1:] for p in pts], float)
    if len(xy) > k > 1:
        pad = np.pad(xy, ((k // 2, k - 1 - k // 2), (0, 0)), mode="edge")
        ker = np.ones(k) / k
        xy = np.stack([np.convolve(pad[:, j], ker, mode="valid") for j in range(2)], 1)
    return dict(zip(f.tolist(), map(tuple, xy)))


def dibujar_campo(campo: Campo, ancho_px: int, margen=3.0):
    esc = ancho_px / (campo.largo + 2 * margen)
    alto = int(round((campo.ancho + 2 * margen) * esc))
    img = np.zeros((alto, ancho_px, 3), np.uint8)
    # césped a franjas
    n = 14
    for i in range(n):
        x0, x1 = int(i * ancho_px / n), int((i + 1) * ancho_px / n)
        img[:, x0:x1] = (46, 125, 50) if i % 2 == 0 else (52, 138, 56)
    a_px = lambda p: ((np.asarray(p, float) + margen) * esc)
    for poly in campo.lineas():
        cv2.polylines(img, [np.int32(a_px(poly) * 4)], False, (235, 235, 235), 2, cv2.LINE_AA, shift=2)
    cv2.circle(img, tuple(np.int32(a_px((campo.largo / 2, campo.ancho / 2)))), 3, (235, 235, 235), -1, cv2.LINE_AA)
    return img, a_px, esc


def main(args):
    tracks, f0, f1, fps = leer(args.detecciones)
    campo = cargar_calibracion(args.calibracion, avisar=False)[0] if args.calibracion else Campo()
    min_frames = int(args.min_segundos * fps)
    k = max(1, int(args.suavizado * fps))

    # Solo tracks con suficiente duración y dentro de las líneas (fuera suele ser público o banquillo)
    pos = {}
    for tid, t in tracks.items():
        if len(t["pts"]) < min_frames:
            continue
        s = suavizar(t["pts"], k)
        s = {fr: p for fr, p in s.items() if -1 <= p[0] <= campo.largo + 1 and -1 <= p[1] <= campo.ancho + 1}
        if s:
            pos[tid] = (t["equipo"], s)

    base, a_px, esc = dibujar_campo(campo, args.ancho_px)
    alto_cab = int(args.ancho_px * 0.13)
    r = max(4, int(esc * 0.9))
    paso = max(1, int(round(fps / args.fps)))
    estela = int(args.estela * fps)
    font = cv2.FONT_HERSHEY_SIMPLEX
    escala_txt = args.ancho_px / 1000

    cuadros = []
    for fr in range(f0, f1 + 1, paso):
        lienzo = np.full((base.shape[0] + alto_cab, base.shape[1], 3), (28, 32, 30), np.uint8)
        img = base.copy()
        capa = img.copy()
        for equipo, s in pos.values():
            col = COLORES.get(equipo, COLORES["otros"])
            if fr not in s:
                continue  # sin estelas sueltas de jugadores que ya no se ven
            cola = [s[g] for g in range(fr - estela, fr + 1) if g in s]
            for a, b in zip(cola, cola[1:]):
                cv2.line(capa, tuple(np.int32(a_px(a) * 4)), tuple(np.int32(a_px(b) * 4)), col, max(1, r // 2), cv2.LINE_AA, shift=2)
        img = cv2.addWeighted(capa, 0.45, img, 0.55, 0)
        for equipo, s in pos.values():
            if fr in s:
                c = tuple(np.int32(a_px(s[fr])))
                cv2.circle(img, c, r, COLORES.get(equipo, COLORES["otros"]), -1, cv2.LINE_AA)
                cv2.circle(img, c, r, (255, 255, 255), max(1, r // 4), cv2.LINE_AA)
        lienzo[alto_cab:] = img

        # Cabecera en dos filas: título y tiempo arriba, leyenda abajo
        m = int(args.ancho_px * 0.025)
        e_tit, e_txt = 0.85 * escala_txt, 0.62 * escala_txt
        g_tit = max(1, int(round(2 * escala_txt)))
        y1, y2 = int(alto_cab * 0.42), int(alto_cab * 0.82)
        cv2.putText(lienzo, args.titulo, (m, y1), font, e_tit, (240, 240, 240), g_tit, cv2.LINE_AA)
        t_txt = f"{(fr - f0) / fps:4.1f} s"
        tw = cv2.getTextSize(t_txt, font, e_txt, 1)[0][0]
        cv2.putText(lienzo, t_txt, (args.ancho_px - m - tw, y1), font, e_txt, (170, 170, 170), 1, cv2.LINE_AA)
        x = m + r
        for eq in ("equipo_0", "equipo_1", "otros"):
            cy = y2 - int(cv2.getTextSize("A", font, e_txt, 1)[0][1] / 2)
            cv2.circle(lienzo, (x, cy), r, COLORES[eq], -1, cv2.LINE_AA)
            cv2.circle(lienzo, (x, cy), r, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.putText(lienzo, NOMBRES[eq], (x + r + 8, y2), font, e_txt, (215, 215, 215), 1, cv2.LINE_AA)
            x += r + 8 + cv2.getTextSize(NOMBRES[eq], font, e_txt, 1)[0][0] + int(args.ancho_px * 0.05)
        cuadros.append(lienzo)

    stem = args.out or Path(args.detecciones).stem.replace("_detecciones", "") + "_minimapa"
    OUT.mkdir(parents=True, exist_ok=True)

    # MP4 (mejor calidad y más ligero; LinkedIn lo reproduce en bucle si es corto)
    mp4 = OUT / f"{stem}.mp4"
    vw = cv2.VideoWriter(str(mp4), cv2.VideoWriter_fourcc(*"mp4v"), args.fps, (cuadros[0].shape[1], cuadros[0].shape[0]))
    for c in cuadros:
        vw.write(c)
    vw.release()

    # GIF con una paleta común para todos los cuadros (evita parpadeos de color)
    pil = [Image.fromarray(cv2.cvtColor(c, cv2.COLOR_BGR2RGB)) for c in cuadros]
    paleta = pil[len(pil) // 2].quantize(colors=64, method=Image.Quantize.MEDIANCUT)
    gif_frames = [p.quantize(palette=paleta, dither=Image.Dither.NONE) for p in pil]
    gif = OUT / f"{stem}.gif"
    gif_frames[0].save(gif, save_all=True, append_images=gif_frames[1:], duration=int(1000 / args.fps), loop=0, optimize=True)

    print(f"{len(cuadros)} cuadros ({len(cuadros) / args.fps:.1f} s a {args.fps} fps), {len(pos)} jugadores dibujados")
    print(f"GIF: {gif} ({gif.stat().st_size / 1e6:.1f} MB)")
    print(f"MP4: {mp4} ({mp4.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Minimapa animado a partir de *_detecciones.csv con posiciones en metros")
    ap.add_argument("--detecciones", required=True, help="CSV *_detecciones.csv generado con --calibracion")
    ap.add_argument("--out", default=None, help="Nombre de salida sin extensión (en outputs/videos/)")
    ap.add_argument("--calibracion", default=None, help="JSON de calibración, para usar las medidas del campo (si no, 105 x 68 m)")
    ap.add_argument("--fps", type=int, default=12, help="Cuadros por segundo del GIF")
    ap.add_argument("--ancho-px", type=int, default=900, help="Ancho de la imagen en píxeles")
    ap.add_argument("--titulo", default="Posiciones en el campo (vision por computador)")
    ap.add_argument("--min-segundos", type=float, default=1.0, help="Ignorar tracks más cortos (ruido)")
    ap.add_argument("--suavizado", type=float, default=0.5, help="Ventana de suavizado en segundos")
    ap.add_argument("--estela", type=float, default=1.0, help="Segundos de estela detrás de cada jugador")
    main(ap.parse_args())
