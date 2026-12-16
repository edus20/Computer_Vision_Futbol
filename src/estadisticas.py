"""Estadísticas físicas de un jugador a partir de sus posiciones en el campo (metros)."""

import numpy as np

VEL_MAX_MS = 11.0  # ~40 km/h: por encima es un error de proyección, no un sprint


def track_stats(points, fps, paso=1):
    """Distancia (m), velocidad media y máxima (km/h) de un track a partir de sus posiciones en el campo.

    points: lista de (frame, x_m, y_m). Se suaviza con una media móvil de ~0,5 s para quitar el
    temblor de las cajas, y se ignoran los saltos imposibles (errores de proyección).
    """
    pts = sorted(p for p in points if np.isfinite(p[1]) and np.isfinite(p[2]))
    if len(pts) < 3:
        return None, None, None
    f = np.array([p[0] for p in pts]); xy = np.array([p[1:] for p in pts])
    k = max(1, int(fps * 0.5 / paso))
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
    w = max(1, int(fps / paso))
    vs = [np.hypot(*(xy[i + w] - xy[i])) / ((f[i + w] - f[i]) / fps) * 3.6
          for i in range(0, len(xy) - w) if (f[i + w] - f[i]) <= 1.5 * w * paso]
    vs = [v for v in vs if v <= VEL_MAX_MS * 3.6]
    v_max = float(np.percentile(vs, 95)) if vs else None
    return dist, v_media, v_max
