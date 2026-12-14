"""Calibración manual del campo: relaciona puntos de un frame con su posición real en metros.

Se abre una ventana con el frame del vídeo (izquierda) y un plano del campo (derecha).
Para cada punto: clic en el frame y clic en el plano (en cualquier orden). En el plano, el clic
se ajusta al punto clave más cercano (esquinas, áreas, centro, penalti...) si está a menos de 3 m.
Con 4 o más parejas se calcula la homografía y se dibujan las líneas del campo sobre el frame
(en magenta) para comprobar que encajan.

Conviene guardar varias vistas si la cámara gira mucho (una por cada zona del campo):
el seguimiento se re-ancla a la vista más parecida.

Teclas:
    clic izq.        añadir punto (en el frame o en el plano)
    clic der. / z    deshacer el último punto
    a / d            frame anterior / siguiente (1 s)       A / D  (10 s)
    g                guardar esta vista y seguir calibrando otra
    q / Esc          guardar el archivo y salir (incluye la vista actual si es válida)

Uso (desde la raíz del proyecto):
    python src/calibrar_campo.py --video data/mi_video.mp4 --segundo 60
    python src/calibrar_campo.py --video data/mi_video.mp4 --largo 100 --ancho 64 --out data/mi_video_calibracion.json
"""
import argparse
from pathlib import Path

import cv2
import numpy as np

from campo import (Campo, PlanoCampo, cargar_calibracion, dibujar_lineas_en_imagen, guardar_calibracion, orientar,
                   proyectar, puntos_degenerados)

ROOT = Path(__file__).resolve().parent.parent
SNAP_M = 3.0
COLORES = [(0, 255, 255), (255, 128, 0), (0, 128, 255), (255, 0, 128), (128, 255, 0), (0, 0, 255), (255, 255, 0), (200, 0, 255)]


class Calibrador:
    def __init__(self, video, campo: Campo, segundo: float, ancho_ventana: int, vistas_previas):
        self.cap = cv2.VideoCapture(str(video))
        if not self.cap.isOpened():
            raise SystemExit(f"No se pudo abrir el vídeo: {video}")
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 30.0
        self.total = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.res = (int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        self.campo = campo
        self.claves = campo.puntos_clave()
        self.vistas = list(vistas_previas)

        # Reparto de la ventana: 62% frame, 38% plano
        self.w_frame = int(ancho_ventana * 0.62)
        self.k = self.w_frame / self.res[0]                  # escala frame -> pantalla
        self.h_frame = int(round(self.res[1] * self.k))
        self.plano = PlanoCampo(campo, ancho_ventana - self.w_frame)
        for nombre, p in self.claves.items():
            cv2.circle(self.plano.base, tuple(np.int32(self.plano.a_px(p))), 3, (180, 180, 180), -1)
        self.alto = max(self.h_frame, self.plano.size[1] + 170)

        self.idx = min(self.total - 1, int(segundo * self.fps))
        self.frame = None
        self.pares = []          # [(punto_imagen_px_completos, punto_campo_m, nombre)]
        self.degenerado = False
        self.pend_img = None
        self.pend_campo = None
        self.raton = None
        self.H = None
        self.mensaje = ""
        self._cargar()

    # -- estado ---------------------------------------------------------------------------
    def _cargar(self):
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, self.idx)
        ok, f = self.cap.read()
        if ok:
            self.frame = f
        self.pares, self.pend_img, self.pend_campo, self.H = [], None, None, None

    def mover(self, segundos):
        if self.pares:
            self.mensaje = "Puntos descartados al cambiar de frame"
        self.idx = int(np.clip(self.idx + segundos * self.fps, 0, self.total - 1))
        self._cargar()

    def _recalcular(self):
        self.H = None
        self.degenerado = len(self.pares) >= 4 and puntos_degenerados([p[1] for p in self.pares])
        if len(self.pares) >= 4 and not self.degenerado:
            img = np.float32([p[0] for p in self.pares])
            cam = np.float32([p[1] for p in self.pares])
            H, _ = cv2.findHomography(img, cam, 0)
            if H is not None and abs(np.linalg.det(H)) > 1e-12:
                self.H = orientar(H, self.res)

    def _emparejar(self):
        if self.pend_img is not None and self.pend_campo is not None:
            self.pares.append((self.pend_img, self.pend_campo[0], self.pend_campo[1]))
            self.pend_img = self.pend_campo = None
            self._recalcular()

    def deshacer(self):
        if self.pend_img is not None or self.pend_campo is not None:
            self.pend_img = self.pend_campo = None
        elif self.pares:
            self.pares.pop()
            self._recalcular()

    def guardar_vista(self):
        if self.H is None:
            self.mensaje = ("Puntos alineados: no se puede guardar" if self.degenerado
                            else "Hacen falta al menos 4 parejas de puntos")
            return False
        self.vistas = [v for v in self.vistas if v["frame"] != self.idx]
        self.vistas.append({"frame": self.idx, "H": self.H,
                            "puntos": [{"imagen": [round(float(a), 1) for a in i], "campo": [round(float(b), 2) for b in c], "nombre": n}
                                       for i, c, n in self.pares]})
        self.mensaje = f"Vista guardada (frame {self.idx}). Total: {len(self.vistas)}"
        self.pares, self.H = [], None
        return True

    # -- ratón ----------------------------------------------------------------------------
    def on_mouse(self, event, x, y, flags, _):
        self.raton = (x, y)
        if event == cv2.EVENT_RBUTTONDOWN:
            self.deshacer()
            return
        if event != cv2.EVENT_LBUTTONDOWN:
            return
        if x < self.w_frame and y < self.h_frame:
            self.pend_img = (x / self.k, y / self.k)
        elif x >= self.w_frame and y < self.plano.size[1]:
            m = self.plano.a_m((x - self.w_frame, y))
            nombre, p = min(self.claves.items(), key=lambda kv: np.hypot(*(np.array(kv[1]) - m)))
            if np.hypot(*(np.array(p) - m)) <= SNAP_M:
                self.pend_campo = (tuple(map(float, p)), nombre)
            else:
                self.pend_campo = ((float(m[0]), float(m[1])), "libre")
        self._emparejar()

    # -- dibujo ---------------------------------------------------------------------------
    def dibujar(self):
        lienzo = np.zeros((self.alto, self.w_frame + self.plano.size[0], 3), np.uint8)
        vista = cv2.resize(self.frame, (self.w_frame, self.h_frame), interpolation=cv2.INTER_AREA)
        plano = self.plano.base.copy()

        if self.H is not None:
            # líneas del campo proyectadas sobre el frame (a escala de pantalla)
            H_pant = self.H @ np.diag([1 / self.k, 1 / self.k, 1.0])
            dibujar_lineas_en_imagen(vista, H_pant, self.campo, (255, 0, 255), 1)
            # zona del campo visible en el frame
            visible = proyectar(H_pant, np.vstack([np.stack([np.linspace(0, self.w_frame - 1, 40), np.full(40, self.h_frame - 1)], 1),
                                                   np.stack([np.full(40, self.w_frame - 1), np.linspace(self.h_frame - 1, 0, 40)], 1),
                                                   np.stack([np.linspace(self.w_frame - 1, 0, 40), np.zeros(40)], 1),
                                                   np.stack([np.zeros(40), np.linspace(0, self.h_frame - 1, 40)], 1)]))
            visible = visible[np.isfinite(visible).all(1)]
            visible = np.clip(visible, -50, 200)
            if len(visible) > 2:
                cv2.polylines(plano, [np.int32(self.plano.a_px(visible))], True, (0, 200, 255), 1, cv2.LINE_AA)

        errs = ([float(np.hypot(*(proyectar(self.H, [pi])[0] - np.array(pc)))) for pi, pc, _ in self.pares]
                if self.H is not None else [0.0] * len(self.pares))
        for k, (pi, pc, _) in enumerate(self.pares):
            # en rojo los puntos que no encajan con los demás (probable clic equivocado)
            col = (0, 0, 255) if errs[k] > 1.0 else COLORES[k % len(COLORES)]
            cv2.circle(vista, (int(pi[0] * self.k), int(pi[1] * self.k)), 5, col, 2)
            cv2.putText(vista, str(k + 1), (int(pi[0] * self.k) + 6, int(pi[1] * self.k) - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1)
            cv2.circle(plano, tuple(np.int32(self.plano.a_px(pc))), 5, col, 2)
            cv2.putText(plano, str(k + 1), tuple(np.int32(self.plano.a_px(pc)) + (6, -6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1)
        if self.pend_img is not None:
            cv2.drawMarker(vista, (int(self.pend_img[0] * self.k), int(self.pend_img[1] * self.k)), (255, 255, 255), cv2.MARKER_CROSS, 16, 2)
        if self.pend_campo is not None:
            cv2.drawMarker(plano, tuple(np.int32(self.plano.a_px(self.pend_campo[0]))), (255, 255, 255), cv2.MARKER_CROSS, 16, 2)

        lienzo[:self.h_frame, :self.w_frame] = vista
        lienzo[:plano.shape[0], self.w_frame:] = plano

        # Lupa: zoom x4 alrededor del ratón para clicar con precisión
        if self.raton and self.raton[0] < self.w_frame and self.raton[1] < self.h_frame:
            fx, fy = self.raton[0] / self.k, self.raton[1] / self.k
            r = max(8, int(30 / max(self.k, 1e-6) / 2))
            x0, y0 = int(np.clip(fx - r, 0, self.res[0] - 2 * r)), int(np.clip(fy - r, 0, self.res[1] - 2 * r))
            recorte = self.frame[y0:y0 + 2 * r, x0:x0 + 2 * r]
            if recorte.size:
                lupa = cv2.resize(recorte, (160, 160), interpolation=cv2.INTER_NEAREST)
                cv2.drawMarker(lupa, (int((fx - x0) / (2 * r) * 160), int((fy - y0) / (2 * r) * 160)), (0, 0, 255), cv2.MARKER_CROSS, 20, 1)
                lienzo[self.alto - 160:self.alto, self.w_frame:self.w_frame + 160] = lupa

        # Texto de estado
        y = self.plano.size[1] + 20
        x = self.w_frame + 170
        lineas = [f"Frame {self.idx} ({self.idx / self.fps:.1f} s)",
                  f"Parejas: {len(self.pares)} | vistas guardadas: {len(self.vistas)}"]
        if self.H is not None:
            peor = int(np.argmax(errs))
            lineas.append(f"Error medio {np.mean(errs):.2f} m (max {errs[peor]:.2f} m, punto {peor + 1})")
            if len(self.pares) == 4:
                lineas.append("Con 4 puntos el error es siempre 0: anade 1-2 mas")
            elif errs[peor] > 1.0:
                lineas.append(f"Punto {peor + 1} en rojo: revisa ese clic")
        elif self.degenerado:
            lineas.append("Puntos alineados (p.ej. todos en la linea central):")
            lineas.append("anade puntos fuera de esa linea")
        elif self.pares or self.pend_img or self.pend_campo:
            lineas.append(f"Faltan {max(0, 4 - len(self.pares))} parejas")
        if self.pend_img is not None:
            lineas.append("Ahora haz clic en el plano")
        if self.pend_campo is not None:
            lineas.append(f"Ahora haz clic en el frame ({self.pend_campo[1]})")
        if self.mensaje:
            lineas.append(self.mensaje)
        lineas += ["a/d: -1/+1 s  A/D: -10/+10 s", "z/clic der.: deshacer", "g: guardar vista  q: guardar y salir"]
        for t in lineas:
            cv2.putText(lienzo, t, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (230, 230, 230), 1, cv2.LINE_AA)
            y += 17
        return lienzo


def main(args):
    campo = Campo(largo=args.largo, ancho=args.ancho)
    out = Path(args.out) if args.out else ROOT / "data" / f"{Path(args.video).stem}_calibracion.json"
    previas = []
    if out.exists() and not args.reiniciar:
        campo_prev, previas = cargar_calibracion(out)
        if (campo_prev.largo, campo_prev.ancho) != (campo.largo, campo.ancho):
            print(f"Usando las medidas guardadas en {out}: {campo_prev.largo} x {campo_prev.ancho} m")
            campo = campo_prev
        print(f"{len(previas)} vista(s) ya calibradas en {out}; las nuevas se añaden (usa --reiniciar para empezar de cero)")

    cal = Calibrador(args.video, campo, args.segundo, args.ancho_ventana, previas)
    ventana = "Calibracion del campo"
    cv2.namedWindow(ventana, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(ventana, cal.on_mouse)
    while True:
        cv2.imshow(ventana, cal.dibujar())
        key = cv2.waitKey(30) & 0xFF
        if key == 255:
            if cv2.getWindowProperty(ventana, cv2.WND_PROP_VISIBLE) < 1:
                break
            continue
        cal.mensaje = ""
        if key in (ord("q"), 27):
            break
        elif key == ord("z"):
            cal.deshacer()
        elif key == ord("a"):
            cal.mover(-1)
        elif key == ord("d"):
            cal.mover(1)
        elif key == ord("A"):
            cal.mover(-10)
        elif key == ord("D"):
            cal.mover(10)
        elif key == ord("g"):
            cal.guardar_vista()
    cv2.destroyAllWindows()

    if cal.H is not None:
        cal.guardar_vista()
    if not cal.vistas:
        print("No se guardó ninguna vista (hacen falta al menos 4 parejas de puntos).")
        return
    guardar_calibracion(out, cal.campo, cal.vistas, cal.res)
    print(f"Calibración guardada en {out} ({len(cal.vistas)} vista(s), campo {cal.campo.largo} x {cal.campo.ancho} m)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Calibración manual del campo (homografía imagen -> metros)")
    ap.add_argument("--video", required=True)
    ap.add_argument("--segundo", type=float, default=0.0, help="Segundo del vídeo con el que empezar")
    ap.add_argument("--largo", type=float, default=105.0, help="Largo del campo en metros")
    ap.add_argument("--ancho", type=float, default=68.0, help="Ancho del campo en metros")
    ap.add_argument("--out", default=None, help="Archivo de calibración (por defecto data/<vídeo>_calibracion.json)")
    ap.add_argument("--reiniciar", action="store_true", help="Ignorar las vistas ya guardadas en --out")
    ap.add_argument("--ancho-ventana", type=int, default=1600, help="Ancho de la ventana en píxeles")
    main(ap.parse_args())
