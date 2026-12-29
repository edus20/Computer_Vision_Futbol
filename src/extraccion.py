"""Fase lenta: leer el vídeo, detectar personas y balón, y calcular la homografía de cada frame.

El resultado se guarda en un .npz (ver `extraer`) para poder repetir el seguimiento, los equipos y el
informe en segundos, sin volver a leer el vídeo.
"""
import os
import queue
import shutil
import threading
import time
import zipfile
import zlib
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

from campo import reducir_gris

# Clases del dataset COCO con el que vienen preentrenados los modelos YOLO
PERSON = 0
SPORTS_BALL = 32
TORSO_WH = (10, 14)  # tamaño al que se guarda el torso de cada persona (basta para el color de la camiseta)
CONF_MIN = 0.1       # las detecciones dudosas también se guardan: el tracker las usa para no perder a nadie
CAMPOS = ("frame", "H", "estado", "vista", "personas", "persona_i", "torso", "balon", "balon_i")  # lo que guarda `extraer`


def cargar_modelo(path: str, motor: str, imgsz: int, video_wh, dispositivo: str = "auto"):
    """YOLO con PyTorch o, si motor lo permite, exportado a OpenVINO. Devuelve (modelo, motor, dispositivo).

    El modelo OpenVINO tiene un tamaño de entrada fijo, el del vídeo escalado a imgsz; se exporta una vez
    y se guarda junto al .pt (models/<nombre>_<alto>x<ancho>_openvino_model/). Con dispositivo "auto" usa la
    tarjeta gráfica si OpenVINO la reconoce (unas 4 veces más rápido que la CPU a 1920 px).
    """
    if motor == "auto":
        try:
            import openvino  # noqa: F401
            motor = "openvino"
        except ImportError:
            motor = "pytorch"
    if motor == "pytorch" or not path.endswith(".pt"):
        return YOLO(path), "pytorch", None
    if dispositivo == "auto":
        import openvino
        dispositivo = "gpu" if any(d.startswith("GPU") for d in openvino.Core().available_devices) else "cpu"
    w, h = video_wh
    escala = imgsz / max(w, h)
    hw = (int(np.ceil(h * escala / 32) * 32), int(np.ceil(w * escala / 32) * 32))
    destino = Path(path).with_name(f"{Path(path).stem}_{hw[0]}x{hw[1]}_openvino_model")
    if not destino.exists():
        print(f"Exportando {Path(path).name} a OpenVINO ({hw[1]}x{hw[0]}), solo la primera vez...")
        exportado = YOLO(path).export(format="openvino", imgsz=hw, half=False, verbose=False)
        shutil.move(exportado, destino)
    return YOLO(str(destino), task="detect"), "openvino", "xpu" if dispositivo == "gpu" else "cpu"


def clases_balon(nombres):
    """Clases que son balón: la de COCO si el modelo la conserva; si solo detecta balones, todas (None)."""
    return [SPORTS_BALL] if nombres.get(SPORTS_BALL) == "sports ball" else None


def crear_detector(model_name, ball_model_path, video_wh, imgsz, ball_conf, ball_imgsz, motor, dispositivo):
    """Función frame -> (personas, candidatas a balón), cada una con filas x1, y1, x2, y2, conf.

    Si jugadores y balón usan el mismo modelo y tamaño (lo normal), se detectan en una sola pasada.
    """
    lado = int(np.ceil(max(video_wh) / 32) * 32)  # ampliar por encima del vídeo no aporta detalle
    imgsz, ball_imgsz = min(imgsz, lado), min(ball_imgsz, lado)
    model, m, disp = cargar_modelo(model_name, motor, imgsz, video_wh, dispositivo)
    print(f"Personas: {Path(model_name).stem} a {imgsz} px con {m} ({disp or 'automático'})")

    def pasada(modelo, frame, size, c, clases, dev):
        b = modelo(frame, imgsz=size, conf=c, classes=clases, device=dev, verbose=False)[0].boxes
        return np.c_[b.xyxy.cpu().numpy(), b.conf.cpu().numpy()], b.cls.cpu().numpy()

    if not ball_model_path and imgsz == ball_imgsz:
        def detectar(frame):
            d, cls = pasada(model, frame, imgsz, min(CONF_MIN, ball_conf), [PERSON, SPORTS_BALL], disp)
            return d[(cls == PERSON) & (d[:, 4] >= CONF_MIN)], d[(cls == SPORTS_BALL) & (d[:, 4] >= ball_conf)]
        return detectar

    ball_model, mb, disp_b = cargar_modelo(ball_model_path or model_name, motor, ball_imgsz, video_wh, dispositivo)
    print(f"Balón, en pasada aparte: {Path(ball_model_path or model_name).stem} a {ball_imgsz} px con {mb} ({disp_b or 'automático'})")
    clases = clases_balon(YOLO(ball_model_path).names) if ball_model_path else [SPORTS_BALL]
    return lambda frame: (pasada(model, frame, imgsz, CONF_MIN, [PERSON], disp)[0],
                          pasada(ball_model, frame, ball_imgsz, ball_conf, clases, disp_b)[0])


def recortar_torsos(frame, cajas):
    """Zona del torso (15-50 % de la altura, mitad central) de cada caja, reducida a TORSO_WH."""
    out = np.zeros((len(cajas), TORSO_WH[1], TORSO_WH[0], 3), np.uint8)
    H, W = frame.shape[:2]
    for k, (x1, y1, x2, y2) in enumerate(np.asarray(cajas)[:, :4]):
        w, h = x2 - x1, y2 - y1
        a, b = int(max(0, x1 + 0.25 * w)), int(min(W, np.ceil(x2 - 0.25 * w)))
        c, d = int(max(0, y1 + 0.15 * h)), int(min(H, np.ceil(y1 + 0.5 * h)))
        if b - a >= 3 and d - c >= 3:
            out[k] = cv2.resize(frame[c:d, a:b], TORSO_WH, interpolation=cv2.INTER_AREA)
    return out


def en_hilo(generador, cola=4):
    """Consume un generador en otro hilo y entrega sus elementos en el mismo orden.

    Leer, detectar y seguir la cámara se solapan así (OpenCV y OpenVINO sueltan el GIL).
    """
    q, fin, parar = queue.Queue(cola), object(), threading.Event()

    def poner(x):
        while not parar.is_set():
            try:
                q.put(x, timeout=0.5)
                return
            except queue.Full:
                pass

    def producir():
        try:
            for x in generador:
                poner(x)
                if parar.is_set():
                    return
            poner(fin)
        except BaseException as e:  # el error se relanza en el hilo principal
            poner(e)

    threading.Thread(target=producir, daemon=True).start()
    try:
        while (x := q.get()) is not fin:
            if isinstance(x, BaseException):
                raise x
            yield x
    finally:
        parar.set()


def leer_frames(source, start, end, paso):
    """(número de frame, imagen) de 1 de cada `paso` frames entre start y end."""
    cap = cv2.VideoCapture(str(source))
    cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    try:
        for idx in range(start, end):
            if (idx - start) % paso:
                if not cap.grab():
                    return
                continue
            ok, frame = cap.read()
            if not ok:
                return
            yield idx, frame
    finally:
        cap.release()


def muestrear_video(detectar, source, clave, n_frames=40, ancho=960, conf=0.25):
    """Frames repartidos por TODO el vídeo: torso y caja de cada persona, e imagen reducida en gris.

    Sirve para aprender los colores de los equipos y localizar los rótulos fijos. Se usa el vídeo entero
    aunque solo se procese un tramo: así los colores (y qué equipo es el 0) son los mismos en todo el partido.
    Saltar por un vídeo 4K es lento (varios segundos por salto), así que se guarda junto al vídeo
    (<nombre>_muestra.npz) y se reutiliza mientras no cambien el vídeo ni el modelo (clave).
    """
    cache = Path(source).with_name(Path(source).stem + "_muestra.npz")
    clave = f"{clave}|{os.path.getsize(source)}|{n_frames}|{ancho}|{conf}|{TORSO_WH}"
    if cache.exists():
        with np.load(cache) as d:
            if str(d["clave"]) == clave:
                return {k: d[k] for k in ("torso", "caja", "indice", "grises")}
    print("Muestreando el vídeo entero para aprender los colores (solo la primera vez)...")
    torso, caja, indice, grises = [], [], [], []
    cap = cv2.VideoCapture(str(source))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    for idx in np.linspace(0.02 * total, 0.98 * total, n_frames).astype(int):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ok, frame = cap.read()
        if not ok:
            continue
        p = detectar(frame)[0]
        p = p[p[:, 4] >= conf]
        torso.append(recortar_torsos(frame, p))
        caja.append(p[:, :4])
        indice.append(np.full(len(p), len(grises)))
        grises.append(reducir_gris(frame, ancho))
    cap.release()
    muestra = {"torso": np.concatenate(torso), "caja": np.concatenate(caja),
               "indice": np.concatenate(indice), "grises": np.array(grises, np.uint8)}
    np.savez_compressed(cache, clave=clave, **muestra)
    return muestra


def _juntar(partes):
    """Une bloques consecutivos en uno solo, renumerando a qué frame pertenece cada caja."""
    n0 = np.cumsum([0] + [len(p["frame"]) for p in partes])
    return {k: np.concatenate([p[k] + n for p, n in zip(partes, n0)] if k.endswith("_i") else [p[k] for p in partes])
            for k in CAMPOS}


def _leer_bloque(ruta, clave):
    """El bloque guardado, o None si no existe, es de otro análisis o quedó a medias por un corte."""
    try:
        with np.load(ruta) as d:
            return {k: d[k] for k in CAMPOS} if str(d["clave"]) == clave else None
    except (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile, zlib.error):
        return None


def extraer(source, salida, detectar, start, end, paso, seguidor=None, clave="", bloque=1800):
    """Procesa el tramo y guarda `salida` (.npz). Si ya existe con la misma clave, lo reutiliza.

    seguidor: campo.SeguidorCamara, o None sin calibración.
    Cada `bloque` frames analizados se guardan en <salida>_partes/: si el proceso se corta, al repetir el
    mismo comando sigue por donde iba. La carpeta se borra al terminar.

    Contenido: frame (N), H (N,3,3; NaN sin homografía), estado, vista, personas (M,5: caja y confianza),
    persona_i (M: a qué frame pertenece), torso (M,14,10,3), balon (B,5), balon_i (B).
    """
    salida = Path(salida)
    base = clave
    clave = f"{base}|{start}|{end}|{paso}|{CONF_MIN}|{TORSO_WH}"
    if salida.exists():
        with np.load(salida) as d:
            if str(d["clave"]) == clave:
                print(f"Reutilizando detecciones guardadas: {salida}")
                return {k: d[k] for k in d.files}

    carpeta = salida.with_name(salida.stem + "_partes")
    carpeta.mkdir(parents=True, exist_ok=True)
    tramos = [(a, min(a + bloque * paso, end)) for a in range(start, end, bloque * paso)]

    def ruta(a):
        return carpeta / f"{a:07d}.npz"

    def clave_de(a, b):
        return f"{base}|{a}|{b}|{paso}|{CONF_MIN}|{TORSO_WH}"

    hechos = {a for a, b in tramos if _leer_bloque(ruta(a), clave_de(a, b)) is not None}
    if hechos:
        print(f"Se reanuda: {len(hechos)} de {len(tramos)} bloques ya estaban hechos", flush=True)
    faltan = [t for t in tramos if t[0] not in hechos]
    n_total = sum(len(range(a, b, paso)) for a, b in faltan)

    def detectados(a, b):
        for idx, frame in en_hilo(leer_frames(source, a, b, paso)):
            p, bal = detectar(frame)
            yield idx, frame, p, bal, recortar_torsos(frame, p)

    def empaquetar(filas):
        idx, Hs, estados, vistas, personas, torsos, balones = zip(*filas)
        i = np.arange(len(filas))
        return {"frame": np.array(idx), "H": np.array(Hs), "estado": np.array(estados), "vista": np.array(vistas),
                "personas": np.concatenate(personas), "persona_i": np.repeat(i, [len(p) for p in personas]),
                "torso": np.concatenate(torsos),
                "balon": np.concatenate(balones), "balon_i": np.repeat(i, [len(b) for b in balones])}

    t0, n = time.perf_counter(), 0
    while faltan:
        # Bloques seguidos se leen de un tirón: así la cámara no se pierde entre uno y el siguiente
        k = 1
        while k < len(faltan) and faltan[k][0] == faltan[k - 1][1]:
            k += 1
        racha, faltan = faltan[:k], faltan[k:]
        if seguidor:
            seguidor.reiniciar()
        filas, fin = [], {b: a for a, b in racha}
        for idx, frame, p, b, torso in en_hilo(detectados(racha[0][0], racha[-1][1])):
            H, estado, vista = None, "sin_calibrar", -1
            if seguidor:
                H = seguidor.actualizar(frame, p[p[:, 4] >= 0.25, :4])
                if H is not None:
                    estado, vista = seguidor.estado, seguidor.vista
            filas.append((idx, np.full((3, 3), np.nan) if H is None else H, estado, vista, p, torso, b))
            n += 1
            if n % 300 == 0:
                v = (time.perf_counter() - t0) / n
                print(f"  {n}/{n_total} frames, {v * 1000:.0f} ms por frame, quedan {v * (n_total - n) / 60:.1f} min", flush=True)
            sig = min(idx + paso, racha[-1][1])
            if sig in fin:
                np.savez_compressed(ruta(fin[sig]), clave=clave_de(fin[sig], sig), **empaquetar(filas))
                filas = []
        if filas:  # el vídeo se acabó antes de lo que dice su cabecera, o hay un trozo ilegible
            a, b = next(t for t in racha if t[0] <= filas[0][0] < t[1])
            print(f"AVISO: el vídeo deja de leerse en el frame {filas[-1][0]} (se esperaba llegar al {racha[-1][1]})", flush=True)
            np.savez_compressed(ruta(a), clave=clave_de(a, b), **empaquetar(filas))

    datos = _juntar([p for a, b in tramos if (p := _leer_bloque(ruta(a), clave_de(a, b))) is not None])
    np.savez_compressed(salida, clave=clave, **datos)
    shutil.rmtree(carpeta, ignore_errors=True)
    dt = time.perf_counter() - t0
    print(f"Detección: {n} frames en {dt / 60:.1f} min ({dt / max(1, n) * 1000:.0f} ms por frame)")
    return datos
