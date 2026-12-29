"""Seguimiento de personas: une las detecciones de frames seguidos en tracks.

ByteTrack solo mira cuánto se solapan las cajas, y en los barullos salta de una persona a otra (del
árbitro a un jugador, de un equipo al rival). Aquí, además del solape, se usa:
  - la posición en el campo: se predice en metros y se proyecta a la imagen con la homografía de cada
    frame, así el movimiento de la cámara no cuenta como movimiento del jugador;
  - la camiseta: un track con un color claro nunca se continúa con una persona de otro grupo.
Ante la duda se corta el track. Un corte lo puede arreglar después unir_tracks.py; una mezcla, no.
"""
import numpy as np
from scipy.optimize import linear_sum_assignment

from campo import proyectar

IMPOSIBLE = 1e6


class _Track:
    __slots__ = ("id", "f", "px", "wh", "m", "vm", "vpx", "color", "votos", "n")

    def __init__(self, tid):
        self.id, self.n = tid, 0
        self.m = self.color = None
        self.vm, self.vpx = np.zeros(2), np.zeros(2)
        self.votos = np.zeros(3)

    def actualizar(self, f, caja, m, color, rol, dt):
        px, wh = np.array([(caja[0] + caja[2]) / 2, caja[3]]), caja[2:4] - caja[:2]
        if self.n:
            a = 0.25  # suavizado de la velocidad: una caja que tiembla no debe disparar la predicción
            self.vpx = (1 - a) * self.vpx + a * (px - self.px) / dt
            if m is not None and self.m is not None:
                v = (m - self.m) / dt
                v *= min(1.0, 9.0 / max(1e-9, np.hypot(*v)))
                self.vm = (1 - a) * self.vm + a * v
            self.wh = 0.7 * self.wh + 0.3 * wh
        else:
            self.wh = wh
        self.f, self.px, self.m = f, px, m
        if color is not None:
            self.color = color if self.color is None else 0.8 * self.color + 0.2 * color
        self.votos *= 0.95  # pesan más las últimas apariciones (~20 frames)
        if rol >= 0:
            self.votos[rol] += 1
        self.n += 1

    @property
    def rol(self):
        """Grupo claro del track (0/1 equipo, 2 otros) o -1 si aún no se sabe."""
        k = int(self.votos.argmax())
        return k if self.votos[k] >= 2 and self.votos[k] >= 0.7 * self.votos.sum() else -1


def tapadas(cajas, min_frac=0.3):
    """Cajas cuyo torso queda tapado en buena parte por alguien más cercano a la cámara (pies más abajo)."""
    n = len(cajas)
    out = np.zeros(n, bool)
    if n < 2:
        return out
    x1, y1, x2, y2 = cajas[:, :4].T
    w, h = x2 - x1, y2 - y1
    tx1, tx2, ty1, ty2 = x1 + 0.2 * w, x2 - 0.2 * w, y1 + 0.15 * h, y1 + 0.5 * h
    iw = np.clip(np.minimum(tx2[:, None], x2[None]) - np.maximum(tx1[:, None], x1[None]), 0, None)
    ih = np.clip(np.minimum(ty2[:, None], y2[None]) - np.maximum(ty1[:, None], y1[None]), 0, None)
    frac = iw * ih / np.maximum(1, (tx2 - tx1) * (ty2 - ty1))[:, None]
    delante = y2[None] > y2[:, None]
    return (frac * delante).max(1) > min_frac


def seguir(frames, indice, cajas, H, colores, roles, fps, conf_alta=0.25, max_perdido_s=0.6, min_apariciones=3):
    """Devuelve el track_id de cada detección (-1 = descartada).

    frames: número de cada frame analizado; indice: a qué frame pertenece cada detección (ordenado);
    cajas: (M,5) x1 y1 x2 y2 conf; H: homografía por frame (NaN si no hay); colores: (M,3), NaN si no se
    ve bien; roles: 0/1/2 si el color es claro, -1 si no.
    """
    ids = np.full(len(cajas), -1)
    activos, siguiente = [], 1
    apariciones = {}
    lim = np.searchsorted(indice, np.arange(len(frames) + 1))
    for i, f in enumerate(frames):
        dets = np.arange(lim[i], lim[i + 1])
        activos = [t for t in activos if (f - t.f) / fps <= max_perdido_s]
        c = cajas[dets]
        pies = np.stack([(c[:, 0] + c[:, 2]) / 2, c[:, 3]], 1) if len(c) else np.zeros((0, 2))
        con_H = np.isfinite(H[i]).all()
        metros = proyectar(H[i], pies) if con_H and len(c) else np.full((len(c), 2), np.nan)
        # Predicción de cada track en la imagen de este frame
        pred = np.zeros((len(activos), 2))
        if activos:
            pred = np.array([t.px + t.vpx * (f - t.f) / fps for t in activos])
            if con_H:
                m = np.array([t.m + t.vm * min((f - t.f) / fps, 0.5) if t.m is not None else (np.nan, np.nan) for t in activos])
                en_img = proyectar(np.linalg.inv(H[i]), m)
                bien = np.isfinite(en_img).all(1)
                pred[bien] = en_img[bien]

        libres_t, libres_d = list(range(len(activos))), list(range(len(dets)))
        # Primero las detecciones seguras; con lo que quede sin pareja, las dudosas (gente medio tapada)
        for seguras in (True, False):
            dd = [k for k in libres_d if (c[k, 4] >= conf_alta) == seguras]
            if not dd or not libres_t:
                continue
            C = np.full((len(libres_t), len(dd)), IMPOSIBLE)
            for a, ti in enumerate(libres_t):
                t = activos[ti]
                hueco = (f - t.f) / fps
                alto = t.wh[1]
                d = np.hypot(*(pies[dd] - pred[ti]).T) / alto
                razon = np.abs(np.log((c[dd, 3] - c[dd, 1]) / alto))
                puerta = 0.3 + 0.8 * hueco
                coste = d / puerta + razon
                col = colores[dets[dd]]
                if t.color is not None:
                    coste += 0.5 * np.nan_to_num(np.minimum(1, np.linalg.norm(col - t.color, axis=1) / 60), nan=0.3)
                r = roles[dets[dd]]
                mal = (d > puerta) | (razon > 0.6) | ((t.rol >= 0) & (r >= 0) & (r != t.rol))
                C[a] = np.where(mal, IMPOSIBLE, coste)
            for a, b in zip(*linear_sum_assignment(C)):
                if C[a, b] >= IMPOSIBLE:
                    continue
                t, k = activos[libres_t[a]], dd[b]
                _asignar(t, dets[k], ids, apariciones, f, c[k], metros[k], colores[dets[k]], roles[dets[k]], fps)
                libres_t[a], dd[b] = None, None
                libres_d.remove(k)
            libres_t = [x for x in libres_t if x is not None]
        for k in libres_d:
            if c[k, 4] >= conf_alta:
                t = _Track(siguiente)
                siguiente += 1
                _asignar(t, dets[k], ids, apariciones, f, c[k], metros[k], colores[dets[k]], roles[dets[k]], fps)
                activos.append(t)
    cortos = [t for t, n in apariciones.items() if n < min_apariciones]
    ids[np.isin(ids, cortos)] = -1
    return ids


def _asignar(t, det, ids, apariciones, f, caja, m, color, rol, fps):
    dt = max(1e-6, (f - t.f) / fps) if t.n else 1.0
    t.actualizar(f, caja, m if np.isfinite(m).all() else None, color if np.isfinite(color).all() else None, rol, dt)
    ids[det] = t.id
    apariciones[t.id] = apariciones.get(t.id, 0) + 1
