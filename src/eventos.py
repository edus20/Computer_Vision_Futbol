"""Posesión, pases y pérdidas a partir de los jugadores y la trayectoria del balón.

Idea:
  1. Control: en cada frame, el jugador más cercano al balón lo controla si el balón está junto a
     sus pies (a menos de --radio veces su altura en la imagen) y claramente más cerca que el
     segundo (evita asignar el balón en un barullo). Se mide en la imagen, no en metros: así no
     influyen los errores de la homografía ni que el balón vaya por el aire.
     Un control solo cuenta si dura al menos --min-control segundos y hubo un toque: la velocidad
     del balón cambia. Si sigue igual, solo le pasó cerca (ver hay_toque).
  2. Entre dos controles consecutivos de jugadores distintos:
       - mismo equipo  -> pase completado
       - equipo rival  -> pérdida (para quien lo tenía) / recuperación (para quien lo recibe)
     Si pasa demasiado tiempo entre ambos (--max-vuelo) o falta el balón casi todo ese tiempo,
     no se sabe qué ocurrió y no se cuenta. Si el "receptor" está a menos de --min-pase metros de
     donde estaba el "pasador", casi seguro es el mismo jugador con otro identificador (track
     partido) o un forcejeo: no se cuenta como pase.
     Con el juego parado (casi todos caminan: faltas, goles, saques) no se cuenta nada.
  3. Posesión por equipo: el tiempo desde que un equipo controla el balón hasta que lo controla el
     otro (los huecos largos sin información no cuentan).

La distancia de cada pase se mide entre los pies del pasador al soltar el balón y los del receptor
al controlarlo (en metros, con la homografía).

Necesita detector.py con --calibracion (jugador_id y posiciones en metros) y ball_trajectory.py.

Entrada:  outputs/csv/<nombre>_detecciones.csv y outputs/csv/<nombre>_ball_trajectory.csv
Salida:   outputs/csv/<nombre>_eventos.csv  (un evento por fila)
          outputs/csv/<nombre>_resumen.csv  (por equipo y por jugador)

Limitaciones: los equipos vienen del color de la camiseta (un jugador mal clasificado convierte un
pase en pérdida), el portero suele quedar como "otros" y los pases que no llegan a nadie visible
(fuera de plano, saque de banda) no se cuentan.

Uso (desde la raíz del proyecto):
    python src/eventos.py --detecciones outputs/csv/salida_detecciones.csv
    python src/eventos.py --detecciones outputs/csv/salida_detecciones.csv --video data/mi_video.mp4 --out-video eventos.mp4
"""
import argparse
import csv
import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

EQUIPOS = ("equipo_0", "equipo_1")


def parse_float(s: str) -> float:
    return float(s.replace(",", "."))


def num(x: float, nd: int = 2) -> str:
    return f"{x:.{nd}f}".replace(".", ",")


@dataclass
class Control:
    jugador: int
    equipo: str
    f0: int
    f1: int
    j0: tuple | None   # posición del jugador al empezar (m)
    j1: tuple | None   # posición del jugador al terminar (m)


def leer_jugadores(path):
    """{frame: [(jugador_id, equipo, (x1, y1, x2, y2), (x_m, y_m) | None), ...]} y fps estimados."""
    filas = defaultdict(list)
    equipo_de = defaultdict(Counter)
    ultimo = (0, 0.0)
    with open(path, newline="", encoding="utf-8-sig") as f:
        r = csv.DictReader(f, delimiter=";")
        if "jugador_id" not in r.fieldnames:
            raise SystemExit("El CSV de detecciones no tiene jugador_id: ejecuta detector.py con --calibracion.")
        for row in r:
            frame, jid = int(row["frame"]), int(row["jugador_id"])
            t = parse_float(row["tiempo_s"])
            if frame > ultimo[0]:
                ultimo = (frame, t)
            equipo_de[jid][row["equipo"]] += 1
            caja = tuple(parse_float(row[k]) for k in ("x1", "y1", "x2", "y2"))
            m = (parse_float(row["campo_x_m"]), parse_float(row["campo_y_m"])) if row.get("campo_x_m") else None
            filas[frame].append((jid, caja, m))
    equipo = {j: c.most_common(1)[0][0] for j, c in equipo_de.items()}  # equipo mayoritario del jugador
    # Personas cortadas por el borde inferior (público en primer plano): no se les ven los pies
    alto_img = max((caja[3] for v in filas.values() for _, caja, _ in v), default=0)
    por_frame = {f: [(j, equipo[j], caja, m) for j, caja, m in v if caja[3] < alto_img - 2]
                 for f, v in filas.items()}
    fps = ultimo[0] / ultimo[1] if ultimo[1] > 0 else 30.0
    return por_frame, fps


def leer_balon(path):
    """{frame: (x, y)} en la imagen, de la trayectoria filtrada."""
    out = {}
    with open(path, newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f, delimiter=";"):
            out[int(row["frame"])] = (parse_float(row["x"]), parse_float(row["y"]))
    return out


def leer_balon_m(path):
    """{frame: (x_m, y_m, conf)} solo de las posiciones detectadas (no las interpoladas)."""
    out = {}
    with open(path, newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f, delimiter=";"):
            if row.get("origen") == "detectado" and row.get("campo_x_m"):
                out[int(row["frame"])] = tuple(parse_float(row[k]) for k in ("campo_x_m", "campo_y_m", "conf"))
    return out


def velocidad(balon_m, f0, f1, fps, conf_min=0.3, vmax=35.0, error_max=0.6):
    """Velocidad (vx, vy) en m/s del balón entre dos frames, o None si no se puede medir bien.

    Es la mediana de las velocidades entre pares de detecciones seguras, así que una detección suelta en otro
    sitio no la cambia. Si los puntos no siguen una recta o sale una velocidad imposible, el balón va por el
    aire (la posición en metros no vale) o la trayectoria saltó a otro objeto.
    """
    g = np.array([(f / fps, *balon_m[f][:2]) for f in range(f0, f1 + 1) if f in balon_m and balon_m[f][2] >= conf_min])
    if len(g) < 4 or g[-1, 0] - g[0, 0] < 0.12:
        return None
    i, j = np.triu_indices(len(g), 1)
    lejos = g[j, 0] - g[i, 0] >= 0.06
    v = np.median((g[j, 1:] - g[i, 1:])[lejos] / (g[j, 0] - g[i, 0])[lejos][:, None], axis=0)
    recta = np.median(g[:, 1:] - v * g[:, :1], axis=0) + v * g[:, :1]
    if np.hypot(*v) > vmax or np.median(np.hypot(*(g[:, 1:] - recta).T)) > error_max:
        return None
    return v


def hay_toque(c, balon_m, fps, ventana_s=0.35, dv_min=3.0, dv_rel=0.5, conf_min=0.5, sin_medir_s=0.3, conduce_s=1.0):
    """¿Tocó el balón de verdad el jugador de este control, o solo le pasó cerca?

    Quien lo toca le cambia la velocidad; si el balón sigue igual, solo pasó por delante. Si no se puede medir
    antes o después, se exige que lo tenga cerca más tiempo. Siempre hace falta haber visto el balón con
    seguridad alguna vez: una bota confundida con el balón nunca llega a esa confianza.
    """
    if max((balon_m[f][2] for f in range(c.f0, c.f1 + 1) if f in balon_m), default=0) < conf_min:
        return False
    dur = (c.f1 - c.f0 + 1) / fps
    if dur >= conduce_s:
        return True
    w = round(ventana_s * fps)
    antes, despues = velocidad(balon_m, c.f0 - w, c.f0 + 2, fps), velocidad(balon_m, c.f1 - 2, c.f1 + w, fps)
    if antes is None or despues is None:
        return dur >= sin_medir_s
    return np.hypot(*(despues - antes)) >= max(dv_min, dv_rel * max(np.hypot(*antes), np.hypot(*despues)))


def juego_parado(jugadores, fps, min_vel=1.8, ventana_s=3.0):
    """Función frame -> bool: ¿está el juego parado (falta, gol, saque)?

    Se nota en que la mayoría camina: la velocidad mediana de los jugadores a la vista, en los segundos
    de alrededor, queda por debajo de min_vel (m/s). Es la mediana de desplazamientos de 1,5 s, así que el
    temblor de las posiciones influye poco. Si se ve a menos de 4 jugadores, no se sabe y se da por vivo.
    """
    frames = np.array(sorted(jugadores))
    pos = defaultdict(list)
    for f in frames:
        for j, e, _, m in jugadores[f]:
            if m and e in EQUIPOS:
                pos[j].append((f, *m))
    pos = {j: np.array(p) for j, p in pos.items() if len(p) >= 5}
    t = np.arange(frames[0], frames[-1] + 1, max(1, round(0.25 * fps)))
    vel = defaultdict(list)
    for p in pos.values():
        def media(c):
            a, b = np.searchsorted(p[:, 0], (c - 0.25 * fps, c + 0.25 * fps))
            return p[a:b, 1:].mean(0) if b - a >= 5 else None
        for k in np.where((t >= p[0, 0]) & (t <= p[-1, 0]))[0]:
            a, b = media(t[k] - 0.75 * fps), media(t[k] + 0.75 * fps)
            if a is not None and b is not None:
                vel[k].append(float(np.hypot(*(b - a))) / 1.5)
    med = np.array([np.median(vel[k]) if len(vel[k]) >= 4 else np.nan for k in range(len(t))])

    def parado(f):
        v = med[np.abs(t - f) <= ventana_s * fps]
        v = v[np.isfinite(v)]
        return len(v) > 0 and float(v.mean()) < min_vel
    return parado


def son_dos_personas(jugadores, a, b, fps, min_m=3.0):
    """¿Se vio a la vez a pasador y receptor, a al menos min_m metros uno de otro?

    Si no, puede ser la misma persona, a la que el seguimiento cambió de identificador.
    """
    for f in (a.f1, b.f0):
        for g in sorted(range(f - round(0.3 * fps), f + round(0.3 * fps) + 1), key=lambda g: abs(g - f)):
            m = {j: q for j, _, _, q in jugadores.get(g, ()) if j in (a.jugador, b.jugador) and q}
            if len(m) == 2:
                if math.hypot(*(u - v for u, v in zip(m[a.jugador], m[b.jugador]))) >= min_m:
                    return True
                break
    return False


def solape(a, b):
    """Parte de la caja más pequeña que queda dentro de la otra (0 a 1)."""
    w, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    return w * h / max(1.0, min((c[2] - c[0]) * (c[3] - c[1]) for c in (a, b)))


def poseedor_por_frame(jugadores, balon, radio=0.5, ventaja=0.15, max_alto=0.3, max_solape=0.5, max_bajo=0.25):
    """{frame: (jugador, equipo, distancia_relativa, pos_m)} solo cuando la asignación es clara.

    distancia_relativa = distancia del balón al punto de los pies / altura de la caja del jugador.
    Un balón a más de max_alto alturas por encima de los pies no está jugándose: va en las manos o por el aire.
    Y a más de max_bajo por debajo está varios metros por delante de él, aunque en la imagen parezcan juntos.
    """
    out = {}
    for f, pj in jugadores.items():
        b = balon.get(f)
        if b is None or not pj:
            continue
        d = []
        for j, e, (x1, y1, x2, y2), m in pj:
            h = max(1.0, y2 - y1)
            d.append((math.hypot(b[0] - (x1 + x2) / 2, b[1] - y2) / h, j, e, m))
        d.sort(key=lambda t: t[0])
        x1, y1, x2, y2 = next(c for j, _, c, _ in pj if j == d[0][1])
        if d[0][0] > radio or y2 - b[1] > max_alto * (y2 - y1) or b[1] - y2 > max_bajo * (y2 - y1):
            continue
        if len(d) > 1 and d[1][0] - d[0][0] < ventaja and d[1][1] != d[0][1]:
            continue  # dos jugadores casi a la misma distancia: no se sabe quién la tiene
        if any(e != d[0][2] and solape((x1, y1, x2, y2), c) > max_solape for _, e, c, _ in pj):
            continue  # un rival lo tapa: en la imagen no se distingue cuál de los dos la tiene
        out[f] = d[0][1:3] + (d[0][0], d[0][3])
    return out


def controles(poseedor, fps, min_control_s=0.3, max_hueco_s=0.3, valido=None):
    """Agrupa los frames con el mismo poseedor en controles (toleran huecos cortos).

    valido: función Control -> bool para descartar los que no son un toque (ver hay_toque).
    """
    max_hueco = max(1, round(max_hueco_s * fps))
    out, actual = [], None
    for f in sorted(poseedor):
        j, e, _, pj = poseedor[f]
        if actual and actual.jugador == j and f - actual.f1 <= max_hueco:
            actual.f1 = f
            actual.j1 = pj or actual.j1
            continue
        if actual:
            out.append(actual)
        actual = Control(j, e, f, f, pj, pj)
    if actual:
        out.append(actual)

    def unir(cs, hueco_s):
        """Une controles seguidos del mismo jugador; con un hueco mayor son jugadas distintas."""
        res = []
        for c in cs:
            if res and res[-1].jugador == c.jugador and c.f0 - res[-1].f1 <= hueco_s * fps:
                res[-1].f1, res[-1].j1 = c.f1, c.j1 or res[-1].j1
            else:
                res.append(c)
        return res
    juntos = unir([c for c in out if c.f1 - c.f0 + 1 >= min_control_s * fps], 1.0)
    return unir([c for c in juntos if valido is None or valido(c)], 2.0)


def cobertura(balon, f0, f1):
    """Fracción de frames entre f0 y f1 (exclusivos) con posición del balón."""
    n = f1 - f0 - 1
    return 1.0 if n <= 0 else sum(1 for f in range(f0 + 1, f1) if f in balon) / n


def eventos(ctrl, balon, fps, max_vuelo_s=4.0, min_cobertura=0.5, min_pase_m=3.0, vmax_balon=30.0, min_robo_s=0.5, jugadores=None):
    """Lista de eventos entre controles consecutivos (vmax_balon en m/s: un disparo fuerte ronda 30).

    Entre compañeros a menos de min_pase_m no hay pase (suele ser el mismo jugador con otro
    identificador). Entre rivales tan cerca sí puede haber un robo, pero solo se cuenta si el que
    roba conserva el balón al menos min_robo_s o lo toca después un compañero suyo (si no, es un forcejeo).

    Con jugadores, un pase exige además haber visto a la vez a pasador y receptor (son_dos_personas).
    """
    out = []
    for a, b, sig in zip(ctrl, ctrl[1:], ctrl[2:] + [None]):
        if a.jugador == b.jugador:
            continue
        dt = (b.f0 - a.f1) / fps
        if dt > max_vuelo_s or (dt > 1.0 and cobertura(balon, a.f1, b.f0) < min_cobertura):
            continue  # no se sabe qué pasó entre medias (en menos de 1 s el balón no ha ido lejos)
        dist = math.hypot(b.j0[0] - a.j1[0], b.j0[1] - a.j1[1]) if a.j1 and b.j0 else None
        mismo_equipo = a.equipo == b.equipo
        if dist is not None and dist < min_pase_m:
            sigue = sig is not None and sig.equipo == b.equipo and (sig.f0 - b.f1) / fps <= 2.0
            if mismo_equipo or ((b.f1 - b.f0 + 1) / fps < min_robo_s and not sigue):
                continue  # mismo jugador con otro identificador, o un forcejeo
        # Si el balón se vio todo el rato, ball_trajectory.py ya descartó los saltos imposibles. Lejos de la cámara
        # la distancia entre los dos jugadores exagera lo que recorrió el balón y se perderían pases buenos.
        seguido = b.f0 - a.f1 > 2 and cobertura(balon, a.f1, b.f0) > 0.9
        if dist is not None and not seguido and dist > vmax_balon * max(dt, 1 / fps):
            continue  # el balón no puede ir tan rápido: uno de los dos controles está mal asignado
        if mismo_equipo and jugadores and not son_dos_personas(jugadores, a, b, fps):
            continue
        if a.equipo in EQUIPOS and b.equipo in EQUIPOS:
            tipo = "pase" if mismo_equipo else "pérdida"
        else:
            tipo = "desconocido"  # interviene alguien sin equipo (portero, árbitro...)
        out.append(dict(f0=a.f1, f1=b.f0, de=a.jugador, a=b.jugador, equipo_de=a.equipo, equipo_a=b.equipo,
                        distancia_m=dist, duracion_s=dt, origen=a.j1, destino=b.j0, tipo=tipo))
    return out


def posesion(ctrl, fps, max_hueco_s=4.0):
    """Segundos de posesión por equipo: de un control al siguiente si no hay un hueco largo."""
    seg = Counter()
    for a, b in zip(ctrl, ctrl[1:] + [None]):
        fin = b.f0 if b and (b.f0 - a.f1) / fps <= max_hueco_s else a.f1 + 1
        seg[a.equipo] += (fin - a.f0) / fps
    return seg


def resumen(evs, ctrl, fps, seg_pos):
    por_equipo = defaultdict(Counter)
    por_jugador = defaultdict(Counter)
    equipo_j = {}
    for c in ctrl:
        por_jugador[c.jugador]["controles"] += 1
        por_jugador[c.jugador]["tiempo_balon_s"] += (c.f1 - c.f0 + 1) / fps
        equipo_j[c.jugador] = c.equipo
    for e in evs:
        if e["tipo"] == "pase":
            por_equipo[e["equipo_de"]]["pases"] += 1
            if e["distancia_m"] is not None:
                por_equipo[e["equipo_de"]]["metros_pase"] += e["distancia_m"]
                por_equipo[e["equipo_de"]]["pases_medidos"] += 1
            por_jugador[e["de"]]["pases"] += 1
            por_jugador[e["a"]]["recibidos"] += 1
        elif e["tipo"] == "pérdida":
            por_equipo[e["equipo_de"]]["pérdidas"] += 1
            por_equipo[e["equipo_a"]]["recuperaciones"] += 1
            por_jugador[e["de"]]["pérdidas"] += 1
            por_jugador[e["a"]]["recuperaciones"] += 1
    total_pos = sum(seg_pos[e] for e in EQUIPOS) or 1.0
    for e in EQUIPOS:
        por_equipo[e]["posesion_s"] = seg_pos[e]
        por_equipo[e]["posesion_pct"] = 100 * seg_pos[e] / total_pos
    return por_equipo, por_jugador, equipo_j


def render(video, out_video, jugadores, balon, poseedor, ctrl, evs, fps, ancho=1920):
    """Vídeo de revisión: balón, jugador con el balón resaltado y el último evento escrito arriba."""
    import cv2
    f0, f1 = min(jugadores), max(jugadores)
    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        raise SystemExit(f"No se pudo abrir el vídeo: {video}")
    cap.set(cv2.CAP_PROP_POS_FRAMES, f0)
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    k = min(1.0, ancho / w)
    size = (round(w * k), round(h * k))
    paso = min((b - a for a, b in zip(sorted(jugadores), sorted(jugadores)[1:])), default=1)
    writer = cv2.VideoWriter(out_video, cv2.VideoWriter_fourcc(*"mp4v"), fps / paso, size)
    colores = {"equipo_0": (255, 191, 0), "equipo_1": (147, 20, 255)}
    en_control = {f: c for c in ctrl for f in range(c.f0, c.f1 + 1)}
    texto, hasta = "", -1
    eventos_en = {e["f1"]: e for e in evs}
    for f in range(f0, f1 + 1):
        if f not in jugadores:
            if not cap.grab():
                break
            continue
        ok, frame = cap.read()
        if not ok:
            break
        c = en_control.get(f)
        for j, e, (x1, y1, x2, y2), _ in jugadores[f]:
            col = colores.get(e, (0, 215, 255))
            grosor = 6 if c and c.jugador == j else 2
            cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), col, grosor)
            cv2.putText(frame, str(j), (int(x1), int(y1) - 8), cv2.FONT_HERSHEY_SIMPLEX, 1.5, col, 3)
        if f in balon:
            cv2.circle(frame, (int(balon[f][0]), int(balon[f][1])), 18, (0, 255, 0), 4)
        if f in eventos_en:
            e = eventos_en[f]
            dist = "" if e["distancia_m"] is None else f" {e['distancia_m']:.0f} m"
            texto, hasta = f"{e['tipo'].upper()} {e['de']} -> {e['a']}{dist}", f + int(2 * fps)
        cab = f"t={f / fps:.1f}s  " + (f"balon: {c.jugador} ({c.equipo})" if c else "balon: -")
        cv2.putText(frame, cab, (40, h - 160), cv2.FONT_HERSHEY_SIMPLEX, 2.2, (255, 255, 255), 5)
        if f <= hasta:
            cv2.putText(frame, texto, (40, h - 60), cv2.FONT_HERSHEY_SIMPLEX, 2.2, (0, 255, 255), 5)
        writer.write(cv2.resize(frame, size, interpolation=cv2.INTER_AREA) if k < 1 else frame)
    writer.release()
    cap.release()


def analizar(det_path, tray_path, radio=0.5, ventaja=0.15, min_control_s=0.1, max_vuelo_s=4.0, min_pase_m=3.0, ajustar=None):
    """Lee las tablas y devuelve (jugadores, fps, balon, poseedor, controles, eventos).

    ajustar: función jugadores -> jugadores para corregirlos antes de usarlos.
    """
    jugadores, fps = leer_jugadores(det_path)
    if ajustar:
        jugadores = ajustar(jugadores)
    balon = leer_balon(tray_path)
    poseedor = poseedor_por_frame(jugadores, balon, radio, ventaja)
    parado = juego_parado(jugadores, fps)
    balon_m = leer_balon_m(tray_path)
    if balon_m:
        ctrl = controles(poseedor, fps, min_control_s, valido=lambda c: hay_toque(c, balon_m, fps))
    else:  # sin posiciones en metros no se puede medir el toque: se exige más tiempo
        ctrl = controles(poseedor, fps, max(0.3, min_control_s))
    ctrl = [c for c in ctrl if not parado((c.f0 + c.f1) / 2)]
    evs = eventos(ctrl, balon, fps, max_vuelo_s, min_pase_m=min_pase_m, jugadores=jugadores)
    return jugadores, fps, balon, poseedor, ctrl, evs


def procesar(det_path, tray_path=None, radio=0.5, ventaja=0.15, min_control_s=0.1, max_vuelo_s=4.0,
             min_pase_m=3.0, video=None, out_video=None, verbose=True):
    det_path = Path(det_path)
    stem = det_path.stem.removesuffix("_detecciones")
    tray_path = Path(tray_path) if tray_path else det_path.with_name(stem + "_ball_trajectory.csv")
    if not tray_path.exists():
        raise SystemExit(f"No existe {tray_path}: ejecuta antes ball_trajectory.py --calibracion")
    jugadores, fps, balon, poseedor, ctrl, evs = analizar(det_path, tray_path, radio, ventaja, min_control_s, max_vuelo_s, min_pase_m)
    seg_pos = posesion(ctrl, fps, max_vuelo_s)
    por_equipo, por_jugador, equipo_j = resumen(evs, ctrl, fps, seg_pos)

    ev_path = det_path.with_name(stem + "_eventos.csv")
    with open(ev_path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f, delimiter=";")
        w.writerow(["frame_inicio", "frame_fin", "tiempo_s", "tipo", "equipo", "de_jugador", "a_jugador",
                    "equipo_receptor", "distancia_m", "duración_s", "origen_x_m", "origen_y_m", "destino_x_m", "destino_y_m"])
        for e in evs:
            o, d = e["origen"] or ("", ""), e["destino"] or ("", "")
            w.writerow([e["f0"], e["f1"], num(e["f0"] / fps), e["tipo"], e["equipo_de"], e["de"], e["a"], e["equipo_a"],
                        "" if e["distancia_m"] is None else num(e["distancia_m"], 1), num(e["duracion_s"]),
                        *(v if v == "" else num(v, 1) for v in (*o, *d))])

    res_path = det_path.with_name(stem + "_resumen.csv")
    with open(res_path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f, delimiter=";")
        w.writerow(["nivel", "id", "equipo", "posesión_%", "posesión_s", "pases", "recibidos", "pérdidas",
                    "recuperaciones", "distancia_media_pase_m", "controles", "tiempo_con_balón_s"])
        for e in EQUIPOS:
            c = por_equipo[e]
            w.writerow(["equipo", e, e, num(c["posesion_pct"], 0), num(c["posesion_s"], 1), c["pases"], "", c["pérdidas"],
                        c["recuperaciones"], num(c["metros_pase"] / c["pases_medidos"], 1) if c["pases_medidos"] else "", "", ""])
        for j in sorted(por_jugador):
            c = por_jugador[j]
            w.writerow(["jugador", j, equipo_j.get(j, ""), "", "", c["pases"], c["recibidos"], c["pérdidas"],
                        c["recuperaciones"], "", c["controles"], num(c["tiempo_balon_s"], 1)])

    if verbose:
        n_frames = len(jugadores)
        print(f"Frames con balón asignado a un jugador: {sum(1 for f in jugadores if f in poseedor) / max(1, n_frames):.0%}"
              f" | controles: {len(ctrl)}")
        tipos = Counter(e["tipo"] for e in evs)
        print("Eventos: " + (", ".join(f"{k} {v}" for k, v in tipos.most_common()) or "ninguno"))
        for e in EQUIPOS:
            c = por_equipo[e]
            print(f"  Equipo {e}: posesión {c['posesion_pct']:.0f}% | pases {c['pases']} | pérdidas {c['pérdidas']}"
                  f" | recuperaciones {c['recuperaciones']}")
        print(f"Guardado: {ev_path}\nGuardado: {res_path}")
    if video and out_video:
        if Path(out_video).parent == Path("."):
            carpeta = Path(__file__).resolve().parent.parent / "outputs" / "videos"
            carpeta.mkdir(parents=True, exist_ok=True)
            out_video = str(carpeta / out_video)
        render(video, out_video, jugadores, balon, poseedor, ctrl, evs, fps)
        if verbose:
            print(f"Vídeo de revisión: {out_video} (caja gruesa = jugador con el balón, círculo verde = balón)")
    return evs, ctrl, poseedor


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--detecciones", required=True, help="CSV *_detecciones.csv (con jugador_id y campo_x_m)")
    ap.add_argument("--trayectoria", default=None, help="CSV *_ball_trajectory.csv (por defecto, el del mismo nombre)")
    ap.add_argument("--radio", type=float, default=0.5, help="Distancia máxima balón-pies para controlarlo, en alturas del jugador")
    ap.add_argument("--ventaja", type=float, default=0.15, help="El más cercano debe estarlo al menos esto más que el segundo (en alturas)")
    ap.add_argument("--min-control", type=float, default=0.1, help="Duración mínima de un control (s)")
    ap.add_argument("--max-vuelo", type=float, default=4.0, help="Tiempo máximo entre dos controles para enlazarlos (s)")
    ap.add_argument("--min-pase", type=float, default=3.0, help="Distancia mínima entre pasador y receptor para contar un pase (m)")
    ap.add_argument("--video", default=None, help="Vídeo original, para generar el vídeo de revisión")
    ap.add_argument("--out-video", default=None, help="Vídeo de revisión (sin carpeta: se guarda en outputs/videos/)")
    a = ap.parse_args()
    procesar(a.detecciones, a.trayectoria, a.radio, a.ventaja, a.min_control, a.max_vuelo, a.min_pase,
             a.video, a.out_video)
