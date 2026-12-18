"""Une los trozos de track que son el mismo jugador y le da un `jugador_id`.

El tracker (ByteTrack) empareja cajas en la imagen frame a frame. Cuando un jugador queda tapado o no
se detecta durante medio segundo o más, casi siempre reaparece con un ID nuevo: en un tramo de 20 s
con unas 17 personas a la vista salen más de 100 tracks. Este paso trabaja después, en metros sobre
el campo, y une el final de un track con el comienzo de otro si:

  * son del mismo equipo,
  * el segundo empieza poco después de que acabe el primero (--max-hueco, 2 s por defecto),
  * y empieza en un sitio al que el jugador pudo llegar corriendo (--vmax, 7 m/s).

Entre todas las uniones posibles se elige el conjunto de menor coste (asignación húngara), así que
cada trozo tiene como mucho un antecesor y un sucesor. Si hay otra opción casi igual de buena (dos
compañeros juntos, típico en una melé) no se une: es preferible un ID partido a uno mezclado.
Necesita calibración (columnas campo_x_m).

Antes, detector.py hace lo contrario con partir_por_color: si el tracker saltó de un jugador a otro
del equipo rival (pasa en los barullos), el color de la camiseta cambia de forma sostenida a mitad
del track y se parte ahí. Así cada trozo tiene un solo equipo y se puede unir con el correcto.

Límite: no reconoce a un jugador que vuelve tras mucho tiempo fuera de plano ni distingue a dos
compañeros que se cruzan mientras están tapados. Para eso haría falta apariencia (dorsal, cara...).

Uso:
    python src/unir_tracks.py --detecciones outputs/csv/prueba_detecciones.csv

Añade la columna jugador_id a <nombre>_detecciones.csv y escribe <nombre>_jugadores.csv.
"""

import argparse
import csv
import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from estadisticas import track_stats


def _f(s):
    return float(s.replace(",", ".")) if s not in (None, "") else math.nan


def _num(x, nd=2):
    return "" if x is None or not np.isfinite(x) else f"{x:.{nd}f}".replace(".", ",")


@dataclass
class Tramo:
    tid: int
    equipo: str
    f0: int
    f1: int
    p0: np.ndarray  # posición al empezar (media del primer ~0,5 s)
    p1: np.ndarray  # posición al terminar (media del último ~0,5 s)
    v0: np.ndarray  # velocidad al empezar (m/s)
    v1: np.ndarray  # velocidad al terminar (m/s)


def cortes_por_color(colores, min_run):
    """Posiciones de la secuencia donde el color pasa de un equipo al otro de forma sostenida.

    colores: color de cada aparición del track (0, 1 o None si es de otro grupo o no se pudo medir).
    Los None no cuentan: un jugador tapado o en sombra no cambia de equipo. Las rachas de menos de
    min_run apariciones se consideran ruido y se absorben en las vecinas.
    """
    rachas = []  # [color, apariciones, posición de la primera]
    for i, c in enumerate(colores):
        if c is None:
            continue
        if rachas and rachas[-1][0] == c:
            rachas[-1][1] += 1
        else:
            rachas.append([c, 1, i])
    while len(rachas) > 1:
        k = min(range(len(rachas)), key=lambda j: rachas[j][1])
        if rachas[k][1] >= min_run:
            break
        del rachas[k]  # la racha corta desaparece; si sus vecinas son del mismo color, se juntan
        if 0 < k < len(rachas) and rachas[k - 1][0] == rachas[k][0]:
            rachas[k - 1][1] += rachas[k][1]
            del rachas[k]
    return [r[2] for r in rachas[1:]]


def partir_por_color(track_ids, colores, min_run):
    """Parte los tracks en los que el tracker saltó de un jugador a uno del otro equipo.

    track_ids y colores van fila a fila, en orden de frame. Devuelve los nuevos track_id (los
    trozos posteriores al primero reciben IDs nuevos, mayores que todos los existentes) y el
    número de cortes.
    """
    filas = defaultdict(list)
    for i, t in enumerate(track_ids):
        filas[t].append(i)
    nuevos = list(track_ids)
    siguiente = max(track_ids, default=0) + 1
    n_cortes = 0
    for t, idx in filas.items():
        cortes = cortes_por_color([colores[i] for i in idx], min_run)
        for pos in cortes:
            for i in idx[pos:]:
                nuevos[i] = siguiente
            siguiente += 1
            n_cortes += 1
    return nuevos, n_cortes


def _extremo(pts, fps, ventana_s, final):
    """Posición y velocidad medias en la primera (o última) ventana del tramo."""
    f = pts[:, 0]
    sel = pts[f >= f[-1] - ventana_s * fps] if final else pts[f <= f[0] + ventana_s * fps]
    p = sel[:, 1:].mean(0)
    v = np.zeros(2)
    if len(sel) >= 3 and sel[-1, 0] > sel[0, 0]:
        t = (sel[:, 0] - sel[0, 0]) / fps
        v = np.array([np.polyfit(t, sel[:, j], 1)[0] for j in (1, 2)])
        v *= min(1.0, 8.0 / max(1e-9, np.hypot(*v)))  # una caja que tiembla no es un sprint de 30 km/h
    return p, v


def construir_tramos(posiciones, equipos, fps, ventana_s=0.5):
    tramos = []
    for tid, pts in posiciones.items():
        pts = np.array(sorted(p for p in pts if np.isfinite(p[1]) and np.isfinite(p[2])))
        if len(pts) == 0:
            continue
        p0, v0 = _extremo(pts, fps, ventana_s, final=False)
        p1, v1 = _extremo(pts, fps, ventana_s, final=True)
        tramos.append(Tramo(tid, equipos[tid], int(pts[0, 0]), int(pts[-1, 0]), p0, p1, v0, v1))
    return tramos


def coste_union(a: Tramo, b: Tramo, fps, max_hueco_s, vmax, radio):
    """Coste de que b sea la continuación de a (inf si es imposible). < 1 = unión aceptable."""
    dt = (b.f0 - a.f1) / fps
    if dt <= 0 or dt > max_hueco_s or a.equipo != b.equipo:
        return math.inf
    alcance = radio + vmax * dt
    t_ext = min(dt, 1.0)  # la velocidad solo se extrapola un segundo: luego el jugador puede girar
    d = min(np.hypot(*(b.p0 - a.p1)),                 # quieto
            np.hypot(*(b.p0 - (a.p1 + a.v1 * t_ext))),  # siguiendo la carrera de a
            np.hypot(*((b.p0 - b.v0 * t_ext) - a.p1)))  # deshaciendo la carrera de b
    if d > alcance:
        return math.inf
    return d / alcance + 0.25 * dt / max_hueco_s


def unir(tramos, fps, max_hueco_s=2.0, vmax=7.0, radio=1.5, margen=0.3):
    """Devuelve {track_id: jugador_id} y el número de uniones hechas.

    margen: una unión se descarta si el final o el comienzo tiene otra opción con coste < coste + margen.
    """
    n = len(tramos)
    if n == 0:
        return {}, 0
    C = np.full((n, n), 1e6)
    for i, a in enumerate(tramos):
        for j, b in enumerate(tramos):
            if i != j:
                c = coste_union(a, b, fps, max_hueco_s, vmax, radio)
                if c < 1:
                    C[i, j] = c
    filas, cols = linear_sum_assignment(C)
    sucesor = {}
    for i, j in zip(filas, cols):
        if C[i, j] >= 1:
            continue
        otras = min(np.delete(C[i], j).min(initial=1e6), np.delete(C[:, j], i).min(initial=1e6))
        if otras >= C[i, j] + margen:
            sucesor[i] = j
    tiene_antecesor = set(sucesor.values())
    jugador = {}
    # Las cadenas empiezan en los tramos sin antecesor; se numeran por orden de aparición
    inicios = sorted((i for i in range(n) if i not in tiene_antecesor), key=lambda i: (tramos[i].f0, tramos[i].tid))
    for jid, i in enumerate(inicios, start=1):
        while i is not None:
            jugador[tramos[i].tid] = jid
            i = sucesor.get(i)
    return jugador, len(sucesor)


def procesar_csv(path_detecciones, max_hueco_s=2.0, vmax=7.0, radio=1.5, margen=0.3, verbose=True):
    """Añade jugador_id a <nombre>_detecciones.csv y escribe <nombre>_jugadores.csv."""
    path = Path(path_detecciones)
    with open(path, encoding="utf-8-sig") as fh:
        filas = list(csv.DictReader(fh, delimiter=";"))
    if not filas:
        return None
    if "campo_x_m" not in filas[0]:
        raise SystemExit("Las detecciones no tienen posiciones en metros: ejecuta detector.py con --calibracion.")
    cab = [c for c in filas[0].keys() if c != "jugador_id"]

    frames = sorted({int(r["frame"]) for r in filas})
    difs = np.diff(frames)
    paso = int(np.bincount(difs[difs > 0]).argmax()) if (difs > 0).any() else 1
    r_ult = max(filas, key=lambda r: int(r["frame"]))
    fps = int(r_ult["frame"]) / _f(r_ult["tiempo_s"]) if _f(r_ult["tiempo_s"]) > 0 else 30.0

    posiciones, equipos = defaultdict(list), {}
    for r in filas:
        tid = int(r["track_id"])
        posiciones[tid].append((int(r["frame"]), _f(r["campo_x_m"]), _f(r["campo_y_m"])))
        equipos[tid] = r["equipo"]

    tramos = construir_tramos(posiciones, equipos, fps)
    jugador, n_uniones = unir(tramos, fps, max_hueco_s, vmax, radio, margen)
    siguiente = max(jugador.values(), default=0) + 1
    for tid in sorted(posiciones):  # tracks sin ninguna posición en el campo: jugador propio
        if tid not in jugador:
            jugador[tid] = siguiente
            siguiente += 1

    # detecciones: se añade jugador_id justo después de track_id
    i = cab.index("track_id") + 1
    cab_nueva = cab[:i] + ["jugador_id"] + cab[i:]
    with open(path, "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh, delimiter=";")
        w.writerow(cab_nueva)
        for r in filas:
            r["jugador_id"] = jugador[int(r["track_id"])]
            w.writerow([r[c] for c in cab_nueva])

    # resumen por jugador
    miembros = defaultdict(list)
    for tid, jid in jugador.items():
        miembros[jid].append(tid)
    salida = path.with_name(path.name.replace("_detecciones.csv", "_jugadores.csv"))
    if salida == path:
        salida = path.with_name(path.stem + "_jugadores.csv")
    duraciones = {}
    with open(salida, "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh, delimiter=";")
        w.writerow(["jugador_id", "equipo", "tracks", "primer_frame", "último_frame", "tiempo_visible_s",
                    "distancia_m", "velocidad_media_kmh", "velocidad_max_kmh"])
        for jid in sorted(miembros):
            tids = sorted(miembros[jid], key=lambda t: posiciones[t][0][0])
            pts = sorted(p for t in tids for p in posiciones[t])
            dist, vm, vx = track_stats(pts, fps, paso)
            visible = len(pts) * paso / fps
            duraciones[jid] = (pts[-1][0] - pts[0][0]) / fps
            w.writerow([jid, Counter(equipos[t] for t in tids).most_common(1)[0][0], "+".join(map(str, tids)),
                        pts[0][0], pts[-1][0], _num(visible), _num(dist, 1), _num(vm, 1), _num(vx, 1)])

    if verbose:
        dur_track = {t: (max(p[0] for p in v) - min(p[0] for p in v)) / fps for t, v in posiciones.items()}
        tipico_antes = np.mean([dur_track[int(r["track_id"])] for r in filas])
        tipico_despues = np.mean([duraciones[jugador[int(r["track_id"])]] for r in filas])
        print(f"Tracks: {len(posiciones)} -> jugadores: {len(miembros)} ({n_uniones} uniones)")
        print(f"Un jugador visto conserva su ID una media de {tipico_antes:.1f} s antes y {tipico_despues:.1f} s después")
        print(f"Guardado: {path} (columna jugador_id) y {salida}")
    return jugador


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--detecciones", required=True, help="CSV <nombre>_detecciones.csv de detector.py (con calibración)")
    ap.add_argument("--max-hueco", type=float, default=2.0, help="Segundos máximos sin ver al jugador para unir dos trozos")
    ap.add_argument("--vmax", type=float, default=7.0, help="Velocidad máxima supuesta mientras no se ve (m/s)")
    ap.add_argument("--radio", type=float, default=1.5, help="Margen de error de la posición (m)")
    ap.add_argument("--margen", type=float, default=0.3, help="Diferencia de coste mínima con la segunda opción para unir (más alto = más prudente)")
    args = ap.parse_args()
    procesar_csv(args.detecciones, args.max_hueco, args.vmax, args.radio, args.margen)
