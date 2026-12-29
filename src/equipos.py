"""Equipos por el color de la camiseta: agrupa los torsos en dos equipos y "otros" (árbitros, porteros, público)."""
from collections import Counter, defaultdict

import cv2
import numpy as np
from sklearn.cluster import KMeans

from campo import proyectar

OTHER = 2  # grupo de quienes no son de ninguno de los dos equipos
PESO_L = 0.4  # la luminosidad cuenta menos que el tono: un dorsal blanco o una sombra no cambian el equipo
TEAM_NAMES = {0: "equipo_0", 1: "equipo_1", OTHER: "otros"}


POR_TANDA = 50_000


def color_torsos(torsos):
    """Color medio (LAB, con L escalada por PESO_L) de cada torso sin el césped; NaN si casi todo es césped.

    La media, y no la mediana, para que una camiseta a rayas dé siempre un color parecido.
    """
    n = len(torsos)
    if n == 0:
        return np.zeros((0, 3))
    if n > POR_TANDA:  # un partido entero tiene millones de torsos: de una vez no caben en memoria
        return np.concatenate([color_torsos(torsos[i:i + POR_TANDA]) for i in range(0, n, POR_TANDA)])
    plano = torsos.reshape(-1, 1, 3)
    hsv = cv2.cvtColor(plano, cv2.COLOR_BGR2HSV).reshape(n, -1, 3)
    lab = cv2.cvtColor(plano, cv2.COLOR_BGR2LAB).reshape(n, -1, 3).astype(float)
    cesped = (hsv[..., 0] > 35) & (hsv[..., 0] < 85) & (hsv[..., 1] > 60)
    pesos = (~cesped).astype(float)
    cuenta = pesos.sum(1)
    out = (lab * pesos[..., None]).sum(1) / np.maximum(1, cuenta)[:, None]
    out[:, 0] *= PESO_L
    out[cuenta < 20] = np.nan
    return out


def en_el_campo(cajas, H, campo, margen=0.0):
    """Qué cajas tienen los pies dentro del campo (con `margen` metros de tolerancia)."""
    if not len(cajas):
        return np.zeros(0, bool)
    p = proyectar(H, np.stack([(cajas[:, 0] + cajas[:, 2]) / 2, cajas[:, 3]], 1))
    with np.errstate(invalid="ignore"):
        return ((p[:, 0] >= -margen) & (p[:, 0] <= campo.largo + margen)
                & (p[:, 1] >= -margen) & (p[:, 1] <= campo.ancho + margen))


class ModeloEquipos:
    """K-means sobre los colores de una muestra del vídeo entero (extraccion.muestrear_video).

    Con calibración se ignora a quien está fuera del campo: los petos y chándales del banquillo
    confunden a los grupos.
    """

    def __init__(self, muestra, n_clusters=4, seguidor=None, campo=None):
        X = color_torsos(muestra["torso"])
        usar = np.isfinite(X[:, 0])
        if seguidor is not None:
            dentro = np.zeros(len(X), bool)
            for k, g in enumerate(muestra["grises"]):
                sel = np.where(muestra["indice"] == k)[0]
                H = seguidor.homografia_suelta(g, muestra["caja"][sel]) if len(sel) else None
                if H is not None:
                    dentro[sel] = en_el_campo(muestra["caja"][sel], H, campo)
            usar &= dentro
        X = X[usar]
        if len(X) < max(10, n_clusters * 3):
            raise RuntimeError("Muy pocos jugadores detectados para separar equipos. Prueba otro vídeo.")
        km = KMeans(n_clusters=n_clusters, n_init=10, random_state=0).fit(X)
        self.centros = km.cluster_centers_
        tam = Counter(km.labels_)
        # equipo 0 = el de camiseta más rojiza (canal a de LAB): un orden fijo, igual en todas las ejecuciones
        equipos = sorted((c for c, _ in tam.most_common(2)), key=lambda c: -self.centros[c][1])
        self.roles = np.array([equipos.index(c) if c in equipos else OTHER for c in range(n_clusters)])
        d = np.linalg.norm(X - self.centros[km.labels_], axis=1)
        # Un color más raro que casi todos los de su grupo (un peto amarillo, p. ej.) no es de ese equipo
        self.limite = np.array([1.3 * np.percentile(d[km.labels_ == c], 98) for c in range(n_clusters)])
        self.colores = {TEAM_NAMES[r]: "#%02x%02x%02x" % tuple(int(v) for v in cv2.cvtColor(
            np.uint8([[np.clip(self.centros[c] / (PESO_L, 1, 1), 0, 255)]]), cv2.COLOR_LAB2RGB)[0, 0]) for r, c in enumerate(equipos)}
        print(f"Colores aprendidos con {len(X)} personas: " + ", ".join(
            f"{TEAM_NAMES[r]} {tam[c]} ({self.colores.get(TEAM_NAMES[r], '-')})" for c, r in enumerate(self.roles)))

    def clasificar(self, X, max_ratio=0.6):
        """(rol, claro): grupo de cada color (-1 sin color) y si está claramente más cerca de él que de los demás."""
        rol, claro = np.full(len(X), -1), np.zeros(len(X), bool)
        ok = np.isfinite(X).all(1)
        if not ok.any():
            return rol, claro
        D = np.linalg.norm(X[ok][:, None] - self.centros[None], axis=2)
        c = D.argmin(1)
        r = self.roles[c]
        cerca = D[np.arange(len(D)), c]
        raro = cerca > self.limite[c]
        otra = np.where(self.roles[None] == r[:, None], np.inf, D).min(1)  # distancia al grupo rival más parecido
        rol[ok] = np.where(raro, OTHER, r)
        claro[ok] = raro | (cerca <= max_ratio * otra)
        return rol, claro


def equipo_por_track(ids, roles, claros, cajas, metros, img_h, campo=None, min_borde=0.5, min_otros=0.3):
    """{track: grupo} por mayoría de colores claros, y {track: motivo} de los que no son jugadores.

    No son jugadores, aunque su color se parezca al de un equipo:
    - espectadores en primer plano: la caja toca el borde inferior de la imagen en al menos min_borde de
      sus apariciones;
    - árbitro u otros: el color "otros" sale en al menos min_otros de sus apariciones claras;
    - quien está en la banda o el banquillo: su posición mediana queda fuera de las líneas.
    """
    por_track = defaultdict(list)
    for k, t in enumerate(ids):
        if t >= 0:
            por_track[int(t)].append(k)
    equipo, motivo = {}, {}
    for t, k in por_track.items():
        k = np.array(k)
        votos = roles[k][claros[k]] if (claros[k] & (roles[k] >= 0)).sum() >= 3 else roles[k]
        votos = votos[votos >= 0]
        cuenta = np.bincount(votos, minlength=3)
        equipo[t] = int(cuenta.argmax()) if len(votos) else OTHER
        if (cajas[k, 3] >= img_h - 2).mean() >= min_borde:
            motivo[t] = "espectador (borde inferior)"
        elif len(votos) and cuenta[OTHER] >= min_otros * len(votos):
            motivo[t] = "color de otros"
        elif campo is not None and np.isfinite(metros[k]).any():
            x, y = np.nanmedian(metros[k], axis=0)
            if min(x, campo.largo - x, y, campo.ancho - y) < 0:
                motivo[t] = "fuera de las líneas"
        if t in motivo:
            equipo[t] = OTHER
    return equipo, motivo
