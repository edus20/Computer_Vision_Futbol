"""Lo que se puede saber del partido aunque el balón no se vea: dónde se jugó, quién empujó y cuándo se llegó al área.

El balón solo está localizado parte del tiempo, pero los jugadores se ven casi siempre y se agrupan a su alrededor:
la mediana de sus posiciones dice en qué zona se está jugando. Aquí no se usa ningún dato por jugador.
"""
from collections import Counter, defaultdict

import numpy as np

from eventos import EQUIPOS


def ataque_inferido(jugadores, min_jug=4, min_dif=1.0):
    """Hacia dónde ataca el equipo 0 ("izq" o "der"), o None si no está claro.

    Cada equipo está, de media, más cerca de la portería que defiende. Supone que no cambian de campo en el vídeo.
    """
    dif = []
    for v in jugadores.values():
        x = [[m[0] for _, e, _, m in v if e == q and m] for q in EQUIPOS]
        if min(map(len, x)) >= min_jug:
            dif.append(np.median(x[0]) - np.median(x[1]))
    d = float(np.mean(dif)) if dif else 0.0
    return None if abs(d) < min_dif else "izq" if d > 0 else "der"


def quitar_porteros(jugadores, ataca0, L, A, min_parte=0.03):
    """Pasa a "otros" al portero al que el color de la ropa metió en el equipo contrario.

    Se le reconoce porque no se mueve de la portería que ese equipo ataca. Un atacante también puede quedarse ahí en
    un córner: por eso solo se aplica si, entre todos los candidatos de un equipo, suman más de min_parte del vídeo.
    """
    if not ataca0:
        return jugadores
    total, dentro = Counter(), Counter()
    for v in jugadores.values():
        for j, e, _, m in v:
            if e in EQUIPOS and m:
                izq = (ataca0 == "izq") == (e == EQUIPOS[0])
                total[j, e] += 1
                dentro[j, e] += (m[0] if izq else L - m[0]) < 11 and abs(m[1] - A / 2) < 10.5
    fijos = defaultdict(set)
    for (j, e), n in total.items():
        if dentro[j, e] >= 0.8 * n:
            fijos[e].add(j)
    fuera = {j for e, js in fijos.items() if sum(total[j, e] for j in js) > min_parte * len(jugadores) for j in js}
    return {f: [(j, "otros" if j in fuera else e, c, m) for j, e, c, m in v] for f, v in jugadores.items()}


def zona_de_juego(jugadores, parado, fps, t0, t1, min_jug=4):
    """Dónde se juega en cada segundo: metros desde la línea de fondo izquierda, o None (parado o no se sabe)."""
    por_s = defaultdict(list)
    for f, v in jugadores.items():
        x = [m[0] for _, e, _, m in v if e in EQUIPOS and m]
        if len(x) >= min_jug:
            por_s[int(f / fps - t0)].append(np.median(x))
    return [round(float(np.median(por_s[s])), 1) if s in por_s and not parado((t0 + s + 0.5) * fps) else None
            for s in range(int(np.ceil(t1 - t0)))]


def llegadas(jugadores, balon_m, parado, fps, paso, ataca0, L, A, conf_min=0.5, junta_s=8.0, min_s=0.33):
    """Veces que se vio el balón dentro de un área con algún atacante también dentro: [{t, fin, lado}].

    Exigir un atacante descarta los saques de puerta y las cesiones al portero. Las que están a menos de junta_s
    segundos son la misma.
    """
    if not ataca0:
        return []
    out = []
    for lado in ("izq", "der"):
        fondo = (lambda x: x) if lado == "izq" else (lambda x: L - x)
        ataca = EQUIPOS[0 if ataca0 == lado else 1]
        grupos = []
        for f, (x, y, c) in sorted(balon_m.items()):
            if c > conf_min and 0 <= fondo(x) < 16.5 and abs(y - A / 2) < 20.16:
                if grupos and f - grupos[-1][-1] <= junta_s * fps:
                    grupos[-1].append(f)
                else:
                    grupos.append([f])
        for g in grupos:
            n = [sum(e == ataca and bool(m) and fondo(m[0]) < 20 and abs(m[1] - A / 2) < 22 for _, e, _, m in jugadores.get(f, ())) for f in g]
            if len(g) * paso / fps >= min_s and np.median(n) >= 1 and not parado((g[0] + g[-1]) / 2):
                out.append(dict(t=g[0] / fps, fin=g[-1] / fps, lado=lado))
    return sorted(out, key=lambda q: q["t"])


def tercios_de_juego(zona, L):
    """Parte del tiempo que se jugó en cada tercio, de izquierda a derecha; None si hay menos de un minuto."""
    x = np.array([z for z in zona if z is not None], float)
    return None if len(x) < 60 else np.bincount(np.clip(x / L * 3, 0, 2).astype(int), minlength=3) / len(x)


def empuje(zona, L, paso_s):
    """Metros, de media, a los que se jugó del centro del campo en cada intervalo (+ hacia la derecha), o None."""
    out = []
    for a in range(0, len(zona), paso_s):
        x = [z for z in zona[a:a + paso_s] if z is not None]
        out.append(float(np.mean(x)) - L / 2 if len(x) >= paso_s / 4 else None)
    return out


def mejor_racha(valores, signo, min_n=3):
    """(primero, último) de la racha más larga de intervalos seguidos en que se jugó hacia ese lado, o None."""
    mejor, ini = None, None
    for i, v in enumerate([*valores, None]):
        if v is not None and v * signo > 0:
            ini = i if ini is None else ini
        else:
            if ini is not None and i - ini >= min_n and (mejor is None or i - ini > mejor[1] - mejor[0] + 1):
                mejor = (ini, i - 1)
            ini = None
    return mejor


def sentido(origen, destino, derecha):
    """"adelante", "lateral" o "atras", según hacia dónde ataca quien pasa (45 grados a cada lado)."""
    dx, dy = (destino[0] - origen[0]) * (1 if derecha else -1), abs(destino[1] - origen[1])
    return "lateral" if abs(dx) < dy else "adelante" if dx > 0 else "atras"


def zona_propia(x, L, derecha):
    """0 defensa, 1 medio, 2 ataque, para un equipo que ataca hacia la derecha (o no)."""
    z = min(2, max(0, int(x / L * 3)))
    return z if derecha else 2 - z
