"""La aplicación: elegir un vídeo, señalar el campo, analizarlo, revisar las jugadas y obtener el informe.

    python src/app.py        (en Windows basta con abrir "Abrir Pizarra.bat")

Es una página que solo funciona en este ordenador: el vídeo no se copia ni se envía a ningún sitio.
"""
import argparse
import json
import re
import shutil
import subprocess
import sys
import threading
import traceback
import urllib.request
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np

import informe
import partidos
from campo import Campo, cargar_calibracion, error_vista, guardar_calibracion, leer_frame, lineas_en_imagen, orientar, puntos_degenerados

NOMBRE = "Pizarra"
WEB = Path(__file__).resolve().parent / "web"
EDITABLES = {"equipos", "marcador", "ataca0", "desde", "hasta", "largo", "ancho"}
TIPO_VIDEO = {".mp4": "video/mp4", ".m4v": "video/mp4", ".mov": "video/mp4", ".webm": "video/webm", ".mkv": "video/x-matroska"}
dialogo = threading.Lock()


# ------------------------------------------------------------------ vídeo
def elegir_video():
    """Abre la ventana de Windows para elegir un archivo. Devuelve la ruta o None."""
    codigo = ("import tkinter as t,tkinter.filedialog as f,sys;r=t.Tk();r.withdraw();r.attributes('-topmost',1);"
              "sys.stdout.buffer.write(f.askopenfilename(parent=r,title='Elige el vídeo del partido',"
              "filetypes=[('Vídeos','*.mp4 *.mov *.webm *.mkv *.avi *.m4v *.mts'),('Todos','*.*')]).encode())")
    if not dialogo.acquire(blocking=False):
        raise ValueError("La ventana para elegir el vídeo ya está abierta. Mira si ha quedado detrás.")
    try:
        r = subprocess.run([sys.executable, "-c", codigo], capture_output=True, creationflags=partidos.SIN_VENTANA)
        return r.stdout.decode() or None
    finally:
        dialogo.release()


def info_video(ruta):
    cap = cv2.VideoCapture(str(ruta))
    fps, n = cap.get(cv2.CAP_PROP_FPS), cap.get(cv2.CAP_PROP_FRAME_COUNT)
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    ok = cap.isOpened() and cap.read()[0]
    cap.release()
    if not ok or fps <= 0 or n <= 0:
        raise ValueError("Ese archivo no se puede leer como vídeo. Prueba con un MP4.")
    return dict(duracion=round(n / fps, 2), fps=fps, wh=[w, h])


def foto(p, t):
    """Una imagen del vídeo, reducida. Se guarda, porque buscarla en un vídeo grande tarda unos segundos."""
    idx = int(min(max(t, 0), max(0, p["duracion"] - 1)) * p["fps"])
    f = partidos.PARTIDOS / f"{p['id']}_foto_{idx}.jpg"
    if not f.exists():
        img = leer_frame(p["video"], idx)
        if img is None:
            raise ValueError("No se pudo leer esa parte del vídeo")
        k = min(1, 1920 / img.shape[1])
        f.write_bytes(cv2.imencode(".jpg", cv2.resize(img, None, fx=k, fy=k, interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 88])[1].tobytes())
    return f.read_bytes()


# ------------------------------------------------------------------ señalar el campo
def vistas_de(p):
    try:
        return cargar_calibracion(partidos.ruta_campo(p["id"]), avisar=False)[1]
    except (FileNotFoundError, ValueError):
        return []


def calibrar(p, t, puntos, guardar):
    """Homografía a partir de los puntos señalados. x, y van de 0 a 1 sobre la imagen."""
    campo, (w, h) = Campo(p["largo"], p["ancho"]), p["wh"]
    claves = campo.puntos_clave()
    pts = [dict(imagen=[float(q["x"]) * w, float(q["y"]) * h], campo=list(map(float, claves[q["nombre"]])), nombre=q["nombre"]) for q in puntos]
    if len(pts) < 4:
        return dict(ok=False, mensaje=f"Faltan {4 - len(pts)} puntos" if len(pts) < 3 else "Falta 1 punto")
    if puntos_degenerados([q["campo"] for q in pts]):
        return dict(ok=False, mensaje="Los puntos están casi en línea. Añade otro que esté lejos de esa línea.")
    H, _ = cv2.findHomography(np.float32([q["imagen"] for q in pts]), np.float32([q["campo"] for q in pts]), 0)
    if H is None or abs(np.linalg.det(H)) < 1e-12:
        return dict(ok=False, mensaje="Con estos puntos no sale un campo. Revisa que cada uno esté en su sitio.")
    H = orientar(H, (w, h))
    err = np.nan_to_num(error_vista(H, pts), nan=99.0)
    if guardar:
        if err.max() > 3:
            raise ValueError("Las líneas no encajan todavía. Corrige el punto marcado en rojo.")
        idx = int(t * p["fps"])
        # Vistas muy juntas en el tiempo son la misma: la nueva sustituye a la anterior
        vistas = [v for v in vistas_de(p) if abs(v["frame"] - idx) > p["fps"]]
        guardar_calibracion(partidos.ruta_campo(p["id"]), campo, [*vistas, dict(frame=idx, H=H, puntos=pts)], (w, h))
    return dict(ok=True, errores=[round(float(e), 2) for e in err],
                lineas=[[[round(float(x) / w, 4), round(float(y) / h, 4)] for x, y in tramo] for tramo in lineas_en_imagen(H, campo, (w, h))])


# ------------------------------------------------------------------ lo que ve la página
def ficha(p):
    campo = Campo(p["largo"], p["ancho"])
    a = partidos.analisis
    return {**{k: v for k, v in p.items() if k != "video"}, "archivo": Path(p["video"]).name, "hay_video": Path(p["video"]).exists(),
            "vistas": [round(v["frame"] / p["fps"], 1) for v in vistas_de(p)],
            "tonos": [informe.TONOS[t] for t in partidos.tonos(p)], "nombres": list(partidos.nombres(p).values()),
            "avance": a.avance if a.pid == p["id"] else None,
            "claves": campo.puntos_clave(), "lineas": [x.round(2).tolist() for x in campo.lineas(1)]}


def editar(pid, v):
    if set(v) - EDITABLES:
        raise ValueError("campo desconocido")
    with partidos.cerrojo:
        p = partidos.leer(pid)
        if "equipos" in v:
            v["equipos"] = [dict(nombre=str(q["nombre"]).strip()[:40], color=q["color"]) for q in v["equipos"]]
            if len(v["equipos"]) != 2 or any(q["color"] not in partidos.COLORES for q in v["equipos"]):
                raise ValueError("equipos no válidos")
        if "marcador" in v:
            v["marcador"] = str(v["marcador"])[:12]
        if v.get("ataca0") not in (None, "izq", "der"):
            raise ValueError("lado no válido")
        for k, lo, hi in (("largo", 80, 125), ("ancho", 40, 95)):
            if k in v:
                v[k] = float(v[k])
                if not lo <= v[k] <= hi:
                    raise ValueError(f"El {k} del campo debe estar entre {lo} y {hi} metros")
                if v[k] != p[k] and vistas_de(p):
                    raise ValueError("Para cambiar las medidas, borra antes el campo señalado")
        for k in ("desde", "hasta"):
            if k in v:
                v[k] = min(max(float(v[k]), 0), p["duracion"])
        if v.get("hasta", p["hasta"]) - v.get("desde", p["desde"]) < 5:
            raise ValueError("El trozo que quieres analizar es demasiado corto")
        return partidos.cambiar(pid, **v)


def hacer(ruta, d):
    """Las acciones de la página. Devuelve lo que se manda como JSON."""
    if ruta == "/api/nuevo":
        video = d.get("video") or elegir_video()
        return dict(id=partidos.crear(Path(video), info_video(video))["id"] if video else None)
    if ruta == "/api/salir":
        partidos.analisis.detener()
        threading.Timer(0.3, servidor.shutdown).start()
        return {}
    pid, accion = re.fullmatch(r"/api/p/([a-z0-9_]+)/(\w+)", ruta).groups()
    p = partidos.leer(pid)
    ocupado = partidos.analisis.pid == pid
    if ocupado and accion in ("editar", "borrar", "calibrar", "sincampo"):
        raise ValueError("Espera a que termine el análisis, o páralo antes")
    if accion == "editar":
        return ficha(editar(pid, d))
    if accion == "calibrar":
        return calibrar(p, float(d["t"]), d["puntos"], bool(d.get("guardar")))
    if accion == "sincampo":
        partidos.ruta_campo(pid).unlink(missing_ok=True)
    elif accion == "analizar":
        if not vistas_de(p):
            raise ValueError("Antes hay que señalar el campo")
        if not Path(p["video"]).exists():
            raise ValueError("No se encuentra el vídeo. ¿Lo has movido o has desconectado el disco?")
        partidos.analisis.empezar(pid)
    elif accion == "parar" and ocupado:
        partidos.analisis.detener()
    elif accion == "borrar":
        partidos.borrar(pid)
        return {}
    elif accion == "jugada":
        return dict(jugadas=partidos.guardar_jugada(pid, d["jugada"], bool(d.get("quitar")))["jugadas"])
    return ficha(partidos.leer(pid))


class Peticion(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def responder(self, cuerpo, tipo="application/json", codigo=200, **cab):
        cuerpo = json.dumps(cuerpo).encode() if isinstance(cuerpo, (dict, list)) else cuerpo
        self.send_response(codigo)
        for k, v in {"Content-Type": tipo, "Content-Length": len(cuerpo), "Cache-Control": "no-store", **{k.replace("_", "-"): v for k, v in cab.items()}}.items():
            self.send_header(k, str(v))
        self.end_headers()
        self.wfile.write(cuerpo)

    def video(self, ruta):
        """El vídeo por trozos (Range), para poder saltar a cualquier minuto sin cargarlo entero."""
        total = ruta.stat().st_size
        m = re.fullmatch(r"bytes=(\d+)-(\d*)", self.headers.get("Range") or "bytes=0-")
        a = int(m[1]) if m else 0
        b = min(int(m[2]) if m and m[2] else total - 1, total - 1)
        if a > b:
            return self.responder(b"", codigo=416, Content_Range=f"bytes */{total}")
        self.send_response(206)
        for k, v in (("Content-Type", TIPO_VIDEO.get(ruta.suffix.lower(), "application/octet-stream")), ("Accept-Ranges", "bytes"),
                     ("Content-Range", f"bytes {a}-{b}/{total}"), ("Content-Length", b - a + 1)):
            self.send_header(k, str(v))
        self.end_headers()
        with open(ruta, "rb") as fh:
            fh.seek(a)
            falta = b - a + 1
            while falta and (trozo := fh.read(min(1 << 20, falta))):
                self.wfile.write(trozo)
                falta -= len(trozo)

    def atender(self, f):
        # Solo se atiende a la propia página: otra web abierta en el navegador no puede hacerse pasar por ella
        if self.headers.get("Host") not in {f"{h}:{self.server.server_port}" for h in ("127.0.0.1", "localhost")}:
            return self.responder(b"", codigo=403)
        try:
            f()
        except (ConnectionError, TimeoutError):
            self.close_connection = True  # el reproductor corta la descarga al saltar a otro minuto
        except KeyError:
            self.responder(dict(error="Eso ya no existe"), codigo=404)
        except (ValueError, TypeError, AttributeError) as e:
            self.responder(dict(error=str(e) or "Petición no válida"), codigo=400)
        except (Exception, SystemExit) as e:  # noqa: BLE001
            traceback.print_exc()
            self.responder(dict(error=f"Algo ha fallado: {e}"), codigo=500)

    def do_GET(self):
        self.atender(self.get)

    def do_POST(self):
        self.atender(self.post)

    def get(self):
        u = urlparse(self.path)
        if u.path == "/":
            return self.responder((WEB / "index.html").read_bytes(), "text/html; charset=utf-8")
        if u.path == "/api/partidos":
            return self.responder(dict(app=NOMBRE, colores=partidos.COLORES, partidos=[ficha(p) for p in partidos.todos()]))
        m = re.fullmatch(r"/api/p/([a-z0-9_]+)(?:/(foto|video|informe|pdf))?", u.path)
        if not m:
            return self.responder(b"", codigo=404)
        p = partidos.leer(m[1])
        if not m[2]:
            self.responder(ficha(p))
        elif m[2] == "foto":
            self.responder(foto(p, float(parse_qs(u.query).get("t", ["0"])[0])), "image/jpeg")
        elif m[2] == "video":
            self.video(Path(p["video"]))
        else:
            html = partidos.escribir_informe(p["id"])
            if m[2] == "informe":
                return self.responder(html.read_bytes(), "text/html; charset=utf-8")
            informe.a_pdf(html.resolve())
            pdf = html.with_suffix(".pdf")
            if not pdf.exists():
                raise ValueError("No se pudo crear el PDF: hace falta tener Edge o Chrome")
            nombre = re.sub(r"[^A-Za-z0-9]+", "_", " ".join(partidos.nombres(p).values())).strip("_") or "partido"
            self.responder(pdf.read_bytes(), "application/pdf", Content_Disposition=f'attachment; filename="Informe_{nombre}.pdf"')

    def post(self):
        # Solo se acepta JSON: el navegador no deja que otra web lo envíe sin permiso
        cuerpo = self.rfile.read(int(self.headers.get("Content-Length") or 0))
        if self.headers.get("Content-Type") != "application/json":
            return self.responder(b"", codigo=415)
        self.responder(hacer(urlparse(self.path).path, json.loads(cuerpo or b"{}")))

    def log_message(self, *_):
        pass


def abrir(url):
    """En ventana propia con Edge o Chrome; si no están, en el navegador de siempre."""
    rutas = [shutil.which("msedge"), r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe", r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
             r"C:\Program Files\Google\Chrome\Application\chrome.exe", shutil.which("google-chrome")]
    nav = next((r for r in rutas if r and Path(r).exists()), None)
    if nav:
        subprocess.Popen([nav, f"--app={url}", "--window-size=1360,900"])
    else:
        webbrowser.open(url)


servidor = None

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Aplicación para analizar partidos")
    ap.add_argument("--puerto", type=int, default=8770)
    ap.add_argument("--sin-navegador", action="store_true", help="No abrir la ventana")
    a = ap.parse_args()
    url = f"http://127.0.0.1:{a.puerto}/"
    try:  # si ya estaba abierta, solo se vuelve a mostrar la ventana
        with urllib.request.urlopen(url + "api/partidos", timeout=3) as r:
            if json.load(r).get("app") == NOMBRE:
                abrir(url)
                sys.exit()
    except (OSError, ValueError):
        pass
    servidor = ThreadingHTTPServer(("127.0.0.1", a.puerto), Peticion)
    servidor.daemon_threads = True
    partidos.recuperar_cortados()
    if sys.stdout:
        print(f"{NOMBRE} en {url} (Ctrl+C para cerrar)", flush=True)
    if not a.sin_navegador:
        abrir(url)
    try:
        servidor.serve_forever()
    except KeyboardInterrupt:
        pass
    partidos.analisis.detener()
