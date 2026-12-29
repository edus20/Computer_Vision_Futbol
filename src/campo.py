"""Modelo del campo en metros y homografía imagen -> campo a lo largo de un vídeo.

Sistema de coordenadas del campo (vista cenital):
    x: de 0 (línea de fondo izquierda) a `largo` (línea de fondo derecha)
    y: de 0 (banda superior) a `ancho` (banda inferior)

La calibración (calibrar_campo.py) da la homografía de uno o varios frames de referencia.
SeguidorCamara la propaga al resto del vídeo estimando el movimiento de la cámara:
  - frame a frame con flujo óptico sobre el fondo (sin personas ni rótulos fijos), y
  - re-anclando periódicamente contra los frames calibrados (ORB + RANSAC) para que
    el error no se acumule.
Funciona bien cuando la cámara gira y hace zoom desde un punto casi fijo (grabación desde
la banda), que es el caso en que todo el fondo se relaciona por una homografía.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


# ----------------------------------------------------------------------------------------
# Modelo del campo
# ----------------------------------------------------------------------------------------
@dataclass
class Campo:
    largo: float = 105.0
    ancho: float = 68.0
    # Medidas reglamentarias de fútbol 11 (iguales en cualquier tamaño de campo)
    area_fondo: float = 16.5
    area_ancho: float = 40.32
    area_peq_fondo: float = 5.5
    area_peq_ancho: float = 18.32
    penalti: float = 11.0
    radio_circulo: float = 9.15

    def puntos_clave(self) -> dict[str, tuple[float, float]]:
        """Puntos fáciles de identificar en la imagen, con sus coordenadas en metros."""
        L, W, cy, r = self.largo, self.ancho, self.ancho / 2, self.radio_circulo
        p = {
            "esquina sup izq": (0, 0), "esquina inf izq": (0, W),
            "esquina sup der": (L, 0), "esquina inf der": (L, W),
            "medio banda sup": (L / 2, 0), "medio banda inf": (L / 2, W),
            "centro": (L / 2, cy),
            "circulo sup": (L / 2, cy - r), "circulo inf": (L / 2, cy + r),
            "circulo izq": (L / 2 - r, cy), "circulo der": (L / 2 + r, cy),
        }
        arco = math.sqrt(max(0.0, r ** 2 - (self.area_fondo - self.penalti) ** 2))
        for lado, x0, d in (("izq", 0.0, 1), ("der", L, -1)):
            for nombre, fondo, ancho in (("area", self.area_fondo, self.area_ancho),
                                         ("area peq", self.area_peq_fondo, self.area_peq_ancho)):
                p[f"{nombre} {lado} fondo sup"] = (x0, cy - ancho / 2)
                p[f"{nombre} {lado} fondo inf"] = (x0, cy + ancho / 2)
                p[f"{nombre} {lado} frontal sup"] = (x0 + d * fondo, cy - ancho / 2)
                p[f"{nombre} {lado} frontal inf"] = (x0 + d * fondo, cy + ancho / 2)
            p[f"penalti {lado}"] = (x0 + d * self.penalti, cy)
            p[f"semicirculo {lado} sup"] = (x0 + d * self.area_fondo, cy - arco)
            p[f"semicirculo {lado} inf"] = (x0 + d * self.area_fondo, cy + arco)
        return p

    def lineas(self, paso_arco: float = 0.5) -> list[np.ndarray]:
        """Líneas del campo como polilíneas en metros (para dibujar o proyectar)."""
        L, W, cy, r = self.largo, self.ancho, self.ancho / 2, self.radio_circulo
        out = [
            np.array([(0, 0), (L, 0), (L, W), (0, W), (0, 0)], float),
            np.array([(L / 2, 0), (L / 2, W)], float),
        ]
        n = max(16, int(2 * math.pi * r / paso_arco))
        a = np.linspace(0, 2 * math.pi, n)
        out.append(np.stack([L / 2 + r * np.cos(a), cy + r * np.sin(a)], 1))
        for x0, d in ((0.0, 1), (L, -1)):
            for fondo, ancho in ((self.area_fondo, self.area_ancho), (self.area_peq_fondo, self.area_peq_ancho)):
                out.append(np.array([(x0, cy - ancho / 2), (x0 + d * fondo, cy - ancho / 2),
                                     (x0 + d * fondo, cy + ancho / 2), (x0, cy + ancho / 2)], float))
            # Semicírculo del área: la parte del círculo de penalti que queda fuera del área
            px = x0 + d * self.penalti
            lim = math.acos(min(1.0, (self.area_fondo - self.penalti) / r))
            a = np.linspace(-lim, lim, 24)
            out.append(np.stack([px + d * r * np.cos(a), cy + r * np.sin(a)], 1))
        return out

    def to_dict(self) -> dict:
        return {"largo": self.largo, "ancho": self.ancho}


# ----------------------------------------------------------------------------------------
# Proyecciones
# ----------------------------------------------------------------------------------------
def proyectar(H: np.ndarray, pts) -> np.ndarray:
    """Aplica la homografía H a puntos Nx2. Devuelve Nx2 (NaN donde el punto no es válido)."""
    pts = np.asarray(pts, float).reshape(-1, 2)
    if len(pts) == 0:
        return pts
    hom = np.hstack([pts, np.ones((len(pts), 1))]) @ H.T
    w = hom[:, 2:3]
    out = hom[:, :2] / np.where(np.abs(w) < 1e-9, np.nan, w)
    out[w[:, 0] <= 0] = np.nan  # detrás de la cámara (por encima del horizonte)
    return out


def orientar(H: np.ndarray, frame_size) -> np.ndarray:
    """Fija el signo de una homografía imagen->campo (H y -H son equivalentes).

    Se elige el signo que da w > 0 en el centro del borde inferior de la imagen, que siempre es
    suelo. Así `proyectar` puede descartar con w <= 0 los puntos por encima del horizonte, y la
    inversa (campo->imagen) da w > 0 para los puntos del campo que están delante de la cámara.
    """
    w, h = frame_size
    return -H if (H[2] @ np.array([w / 2, h - 1, 1.0])) < 0 else H


def lineas_en_imagen(H_img2campo, campo: Campo, frame_size) -> list[np.ndarray]:
    """Líneas del campo proyectadas sobre la imagen con la homografía inversa: polilíneas en píxeles."""
    H_inv = np.linalg.inv(H_img2campo)
    w, h = frame_size
    out = []
    for poly in campo.lineas():
        # densificar para que las rectas se curven bien cerca del horizonte
        dens = []
        for a, b in zip(poly, poly[1:]):
            n = max(2, int(np.hypot(*(b - a)) / 1.0))
            dens.append(np.linspace(a, b, n, endpoint=False))
        dens.append(poly[-1:])
        pts = proyectar(H_inv, np.vstack(dens))
        ok = np.isfinite(pts).all(1) & (np.abs(pts) < 4 * max(h, w)).all(1)
        tramo = []
        for p, v in zip(pts, ok):
            if v:
                tramo.append(p)
            else:
                out.append(np.array(tramo))
                tramo = []
        out.append(np.array(tramo))
    return [t for t in out if len(t) > 1]


def dibujar_lineas_en_imagen(img, H_img2campo, campo: Campo, color=(255, 0, 255), grosor=1):
    """Dibuja las líneas del campo sobre la imagen."""
    for tramo in lineas_en_imagen(H_img2campo, campo, (img.shape[1], img.shape[0])):
        cv2.polylines(img, [np.int32(tramo)], False, color, grosor, cv2.LINE_AA)
    return img


class PlanoCampo:
    """Imagen cenital del campo y conversión metros <-> píxeles del plano."""

    def __init__(self, campo: Campo, ancho_px: int, margen_m: float = 4.0,
                 fondo=(40, 110, 40), linea=(255, 255, 255)):
        self.campo, self.margen = campo, margen_m
        self.escala = ancho_px / (campo.largo + 2 * margen_m)
        self.size = (ancho_px, int(round((campo.ancho + 2 * margen_m) * self.escala)))
        self.base = np.full((self.size[1], self.size[0], 3), fondo, np.uint8)
        for poly in campo.lineas():
            cv2.polylines(self.base, [np.int32(self.a_px(poly))], False, linea, 1, cv2.LINE_AA)

    def a_px(self, pts_m) -> np.ndarray:
        return (np.asarray(pts_m, float) + self.margen) * self.escala

    def a_m(self, pts_px) -> np.ndarray:
        return np.asarray(pts_px, float) / self.escala - self.margen


# ----------------------------------------------------------------------------------------
# Calibración guardada
# ----------------------------------------------------------------------------------------
def puntos_degenerados(pts_campo, tol_m: float = 1.0) -> bool:
    """True si los puntos no fijan una homografía: no hay 4 de ellos sin 3 alineados.

    Ejemplo típico: marcar centro, círculo sup, círculo inf y medio de banda, que están todos
    sobre la línea central. Aunque se añada un quinto punto fuera, la homografía sigue sin
    estar determinada.
    """
    from itertools import combinations
    p = np.asarray(pts_campo, float).reshape(-1, 2)

    def alineados(a, b, c):
        ab, ac = b - a, c - a
        largo = max(np.hypot(*ab), np.hypot(*ac), 1e-9)
        return abs(ab[0] * ac[1] - ab[1] * ac[0]) / largo < tol_m  # distancia a la recta

    for quad in combinations(range(len(p)), 4):
        if not any(alineados(*p[list(tri)]) for tri in combinations(quad, 3)):
            return False
    return True


def error_vista(H, puntos) -> np.ndarray:
    """Error (m) de cada punto calibrado: distancia entre su proyección y su posición en el plano."""
    if not puntos:
        return np.array([])
    img = np.array([q["imagen"] for q in puntos], float)
    cam = np.array([q["campo"] for q in puntos], float)
    return np.hypot(*(proyectar(H, img) - cam).T)


def cargar_calibracion(path, avisar: bool = True) -> tuple[Campo, list[dict]]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    campo = Campo(**data["campo"])
    res = data.get("resolucion")
    vistas = []
    for v in data["vistas"]:
        H = np.array(v["H"], float)
        H = orientar(H, res) if res else H
        puntos = v.get("puntos", [])
        if puntos and puntos_degenerados([q["campo"] for q in puntos]):
            if avisar:
                print(f"AVISO: se ignora la vista del frame {v['frame']}: sus puntos están casi alineados "
                      "y no determinan la homografía. Recalíbrala con puntos fuera de esa línea.")
            continue
        err = error_vista(H, puntos)
        if avisar and len(puntos) > 4 and np.nanmax(err) > 1.5:
            peor = puntos[int(np.nanargmax(err))]["nombre"]
            print(f"AVISO: la vista del frame {v['frame']} tiene un error de hasta {np.nanmax(err):.1f} m "
                  f"(peor punto: {peor}). Revisa ese clic.")
        vistas.append({"frame": int(v["frame"]), "H": H, "puntos": puntos})
    if not vistas:
        raise ValueError(f"{path} no tiene ninguna vista calibrada válida")
    return campo, vistas


def guardar_calibracion(path, campo: Campo, vistas: list[dict], resolucion):
    data = {
        "campo": campo.to_dict(),
        "resolucion": list(resolucion),
        "vistas": [{"frame": int(v["frame"]), "H": np.asarray(v["H"]).tolist(),
                    "puntos": v.get("puntos", [])} for v in vistas],
    }
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(data, indent=1, ensure_ascii=False), encoding="utf-8")


def leer_frame(video, idx: int):
    cap = cv2.VideoCapture(str(video))
    cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
    ok, frame = cap.read()
    cap.release()
    return frame if ok else None


# ----------------------------------------------------------------------------------------
# Seguimiento de la cámara
# ----------------------------------------------------------------------------------------
class SeguidorCamara:
    """Devuelve, frame a frame, la homografía imagen (px a resolución completa) -> campo (m)."""

    def __init__(self, video, vistas: list[dict], frame_size, ancho_trabajo: int = 960,
                 reanclar_cada: int = 15, mascara_fija: np.ndarray | None = None):
        w, h = frame_size
        self.frame_size = (w, h)
        self.s = min(1.0, ancho_trabajo / w)
        self.S = np.diag([self.s, self.s, 1.0])
        self.S_inv = np.linalg.inv(self.S)
        self.small = (int(round(w * self.s)), int(round(h * self.s)))
        self.reanclar_cada = reanclar_cada
        self.mascara_fija = mascara_fija  # 0 donde hay rótulos/marcadores que no se mueven con la cámara
        self.orb = cv2.ORB_create(2000)
        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING)

        self.claves = []
        for v in vistas:
            frame = leer_frame(video, v["frame"])
            if frame is None:
                print(f"AVISO: no se pudo leer el frame calibrado {v['frame']}")
                continue
            g = self._gris(frame)
            kp, des = self.orb.detectAndCompute(g, self.mascara_fija)
            if des is not None:
                self.claves.append({"frame": v["frame"], "H": orientar(v["H"], self.frame_size), "kp": kp, "des": des})
        if not self.claves:
            raise RuntimeError("No se pudo cargar ningún frame calibrado del vídeo")

        self.reiniciar()

    def reiniciar(self):
        """Olvida la posición de la cámara: hay que llamarlo si el siguiente frame no sigue al anterior."""
        self.H = None            # homografía actual (imagen completa -> campo)
        self.prev = None         # gris reducido del frame anterior
        # Seguimiento de puntos desde un frame de referencia local (no se encadenan homografías
        # frame a frame, que acumulan mucho error: se sigue cada punto y se calcula una sola
        # homografía referencia -> actual)
        self.ref_H = None        # homografía imagen->campo del frame de referencia
        self.ref_pts = None      # posición de los puntos en la referencia (reducida)
        self.cur_pts = None      # posición de esos mismos puntos en el frame anterior
        self.n_ini = 0
        self.n = 0
        self.estado = "sin_calibrar"
        self.vista = None        # frame calibrado al que se ancló por última vez

    # -- utilidades ---------------------------------------------------------------------
    def _gris(self, frame):
        return reducir_gris(frame, self.small[0])

    def _mascara(self, cajas):
        m = np.full((self.small[1], self.small[0]), 255, np.uint8) if self.mascara_fija is None else self.mascara_fija.copy()
        for x1, y1, x2, y2 in (np.asarray(cajas, float).reshape(-1, 4) * self.s):
            pad = 0.15 * (x2 - x1)
            cv2.rectangle(m, (int(x1 - pad), int(y1 - pad)), (int(x2 + pad), int(y2 + pad)), 0, -1)
        return m

    def _a_completa(self, M_small):
        """Homografía entre imágenes reducidas -> entre imágenes a resolución completa."""
        return self.S_inv @ M_small @ self.S

    def _anclar(self, g, mask):
        kp, des = self.orb.detectAndCompute(g, mask)
        if des is None or len(kp) < 30:
            return None
        mejor = None
        for c in self.claves:
            pares = self.matcher.knnMatch(des, c["des"], k=2)
            buenos = [m for m, *rest in pares if rest and m.distance < 0.75 * rest[0].distance]
            if len(buenos) < 25:
                continue
            src = np.float32([kp[m.queryIdx].pt for m in buenos])
            dst = np.float32([c["kp"][m.trainIdx].pt for m in buenos])
            M, inl = cv2.findHomography(src, dst, cv2.RANSAC, 3.0)
            if M is None:
                continue
            n_in = int(inl.sum())
            if n_in >= 25 and n_in / len(buenos) > 0.3 and (mejor is None or n_in > mejor[0]):
                mejor = (n_in, orientar(c["H"] @ self._a_completa(M), self.frame_size), c["frame"])  # actual -> clave -> campo
        return mejor

    def _nueva_referencia(self, g, mask):
        pts = cv2.goodFeaturesToTrack(g, 600, 0.01, 8, mask=mask)
        if pts is None or len(pts) < 20:
            self.ref_pts = self.cur_pts = None
            return
        self.ref_H = self.H.copy()
        self.ref_pts = pts.reshape(-1, 2)
        self.cur_pts = self.ref_pts.copy()
        self.n_ini = len(pts)

    def _seguir(self, g):
        """Sigue los puntos hasta el frame actual. Devuelve la homografía imagen->campo o None."""
        p0 = self.cur_pts.reshape(-1, 1, 2).astype(np.float32)
        p1, st, _ = cv2.calcOpticalFlowPyrLK(self.prev, g, p0, None, winSize=(21, 21), maxLevel=3)
        pb, st_b, _ = cv2.calcOpticalFlowPyrLK(g, self.prev, p1, None, winSize=(21, 21), maxLevel=3)
        ok = (st.ravel() == 1) & (st_b.ravel() == 1) & (np.linalg.norm((pb - p0).reshape(-1, 2), axis=1) < 1.0)
        self.ref_pts, self.cur_pts = self.ref_pts[ok], p1.reshape(-1, 2)[ok]
        if len(self.cur_pts) < 15:
            return None
        M, inl = cv2.findHomography(self.ref_pts, self.cur_pts, cv2.RANSAC, 2.0)
        if M is None or inl.sum() < 15:
            return None
        inl = inl.ravel() == 1  # fuera los puntos que se mueven distinto (jugadores, público)
        self.ref_pts, self.cur_pts = self.ref_pts[inl], self.cur_pts[inl]
        return orientar(self.ref_H @ np.linalg.inv(self._a_completa(M)), self.frame_size)

    # -- API --------------------------------------------------------------------------------
    def homografia_suelta(self, gris, cajas_personas=()):
        """Homografía de un frame cualquiera (ya reducido a gris), solo por parecido con las vistas calibradas."""
        res = self._anclar(gris, self._mascara(cajas_personas))
        return None if res is None else res[1]

    def actualizar(self, frame, cajas_personas=()):
        """Procesa el siguiente frame. Devuelve la homografía imagen->campo o None."""
        g = self._gris(frame)
        mask = self._mascara(cajas_personas)

        # 1) Movimiento de la cámara desde la referencia local
        if self.H is not None and self.prev is not None and self.ref_pts is not None:
            H = self._seguir(g)
            if H is not None:
                self.H, self.estado = H, "seguimiento"
            else:
                self.estado = "perdido"  # se mantiene la última homografía
        elif self.H is not None:
            self.estado = "perdido"

        # 2) Re-anclar a los frames calibrados (al inicio, periódicamente o si se perdió)
        anclado = False
        if self.H is None or self.estado == "perdido" or self.n % self.reanclar_cada == 0:
            res = self._anclar(g, mask)
            if res is not None:
                self.H, self.estado, anclado = res[1], "anclado", True
                self.vista = res[2]

        # 3) Renovar los puntos si se anclo, se perdieron o quedan pocos
        if self.H is not None and (anclado or self.ref_pts is None or self.estado == "perdido"
                                   or len(self.cur_pts) < max(40, 0.4 * self.n_ini)):
            self._nueva_referencia(g, mask)

        self.prev = g
        self.n += 1
        return self.H


def reducir_gris(frame, ancho: int):
    """Imagen en gris a `ancho` píxeles (o a su tamaño, si es menor)."""
    g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    h, w = g.shape
    return cv2.resize(g, (ancho, round(h * ancho / w)), interpolation=cv2.INTER_AREA) if w > ancho else g


def mascara_rotulos(imagenes):
    """Detecta zonas que no cambian mientras la cámara se mueve (marcador, logos sobreimpresos).

    imagenes: frames en gris a la resolución de trabajo, repartidos por el vídeo. Devuelve una máscara
    (255 = usable, 0 = rótulo fijo) o None si la cámara apenas se mueve (entonces todo parecería fijo
    y no se puede distinguir).
    """
    grises = [cv2.GaussianBlur(g, (5, 5), 0).astype(np.float32) for g in imagenes]
    if len(grises) < 5:
        return None
    pila = np.stack(grises)
    std = np.std(pila, axis=0)
    # Solo zonas fijas CON textura (texto, logos). Un cielo uniforme también "no cambia",
    # pero no da puntos de seguimiento, así que no hace falta taparlo.
    grad = np.mean([np.abs(cv2.Sobel(g, cv2.CV_32F, 1, 0)) + np.abs(cv2.Sobel(g, cv2.CV_32F, 0, 1)) for g in grises], axis=0)
    fijo = ((std < 4) & (grad > 20)).astype(np.uint8)
    fijo = cv2.dilate(fijo, np.ones((15, 15), np.uint8))
    fijo = cv2.morphologyEx(fijo, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
    if fijo.mean() > 0.3:
        return None
    fijo = cv2.dilate(fijo, np.ones((9, 9), np.uint8))
    return np.where(fijo > 0, 0, 255).astype(np.uint8)
