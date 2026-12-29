"""Afinar el detector de balón con las imágenes marcadas en etiquetar_balon.py y compararlo con COCO.

    python src/entrenar_balon.py                 # recortes + entrenamiento + comparación
    python src/entrenar_balon.py --solo-evaluar  # compara models/balon_partido.pt con el modelo COCO

Se parte del modelo COCO y se conserva su clase "sports ball", así que afina lo que ya sabe. Se entrena con
recortes de 640 px a la misma escala (1920 px) a la que se detecta después: el balón mide unos pocos píxeles
y al reducir la imagen entera desaparecería.

Las imágenes de los minutos reservados (es_prueba) no se usan nunca para entrenar ni para elegir la mejor época.
"""
import argparse
import random
import shutil
from pathlib import Path

import cv2
import numpy as np

from etiquetar_balon import BALON, ROOT, es_prueba, leer_json

SPORTS_BALL = 32
LADO = 640


def recorte(centro, wh, lado=LADO, azar=random):
    """Esquina de un recorte de lado x lado que contiene el centro, en una posición al azar."""
    out = []
    for c, t in zip(centro, wh):
        m = lado * 0.08
        a = c - azar.uniform(m, lado - m)
        out.append(int(min(max(a, 0), t - lado)))
    return out


def etiqueta_yolo(caja, x0, y0, lado=LADO):
    """Caja en píxeles de la imagen -> línea YOLO dentro del recorte, o None si no cae entera dentro."""
    x1, y1, x2, y2 = caja[0] - x0, caja[1] - y0, caja[2] - x0, caja[3] - y0
    if min(x1, y1) < 0 or max(x2, y2) > lado:
        return None
    return f"{SPORTS_BALL} {(x1 + x2) / 2 / lado:.6f} {(y1 + y2) / 2 / lado:.6f} {(x2 - x1) / lado:.6f} {(y2 - y1) / lado:.6f}"


def crear_recortes(base: Path, destino: Path, etiquetas, propuestas, por_balon=3):
    """Escribe los recortes de train y val (nunca de prueba) y el data.yaml. Devuelve cuántos hay de cada uno."""
    azar = random.Random(0)
    if destino.exists():
        shutil.rmtree(destino)
    cuenta = {}
    for f, e in sorted(etiquetas.items()):
        if e == "duda" or es_prueba(int(f)):
            continue
        # Validación: un minuto entero de cada bloque de 5 min
        parte = "val" if (int(f) / 60) % 300 < 60 else "train"
        img = cv2.imread(str(base / "img" / f"{f}.jpg"))
        h, w = img.shape[:2]
        puntos = []
        if e != "no":
            c = ((e[0] + e[2]) / 2, (e[1] + e[3]) / 2)
            puntos += [recorte(c, (w, h), azar=azar) for _ in range(por_balon if parte == "train" else 1)]
        # Recortes sin balón: los errores de COCO en esa imagen (farolas, botas) y una zona al azar
        malos = [p for p in propuestas.get(f, []) if e == "no" or abs((p[0] + p[2]) / 2 - c[0]) + abs((p[1] + p[3]) / 2 - c[1]) > 30][:2]
        puntos += [recorte(((p[0] + p[2]) / 2, (p[1] + p[3]) / 2), (w, h), azar=azar) for p in malos]
        puntos.append((azar.randint(0, w - LADO), azar.randint(0, h - LADO)))
        for k, (x0, y0) in enumerate(puntos):
            linea = etiqueta_yolo(e, x0, y0) if e != "no" else ""
            if linea is None:
                cruza = e[2] > x0 and e[0] < x0 + LADO and e[3] > y0 and e[1] < y0 + LADO
                if cruza:  # balón cortado por el borde: ni con etiqueta ni sin ella
                    continue
                linea = ""
            for sub in ("images", "labels"):
                (destino / sub / parte).mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(destino / "images" / parte / f"{f}_{k}.jpg"), img[y0:y0 + LADO, x0:x0 + LADO], [cv2.IMWRITE_JPEG_QUALITY, 95])
            (destino / "labels" / parte / f"{f}_{k}.txt").write_text(linea)
            cuenta[parte, bool(linea)] = cuenta.get((parte, bool(linea)), 0) + 1
    return cuenta


def puntuar(dets, verdades, umbral, tol=12):
    """(aciertos, falsos, balones) quedándose con las detecciones de confianza >= umbral.

    Acierta si el centro cae a menos de tol píxeles (o de un tamaño de balón) del marcado.
    """
    ac = fa = n = 0
    for f, v in verdades.items():
        libre = v != "no"
        n += libre
        for d in dets[f]:
            if d[4] < umbral:
                continue
            if libre and np.hypot((d[0] + d[2] - v[0] - v[2]) / 2, (d[1] + d[3] - v[1] - v[3]) / 2) <= max(tol, v[2] - v[0]):
                ac += 1
                libre = False
            else:
                fa += 1
    return ac, fa, n


def evaluar(modelos, base, etiquetas, imgsz=1920):
    """Compara modelos en las imágenes reservadas."""
    from ultralytics import YOLO
    verdades = {f: e for f, e in etiquetas.items() if e != "duda" and es_prueba(int(f))}
    print(f"\nPrueba: {len(verdades)} imágenes, {sum(e != 'no' for e in verdades.values())} con balón")
    print(f"{'modelo':<16}{'confianza':>10}{'encontrados':>14}{'falsos por imagen':>20}")
    for m in modelos:
        red = YOLO(str(m))
        dets = {}
        for f in verdades:
            b = red(str(base / "img" / f"{f}.jpg"), imgsz=imgsz, conf=0.02, classes=[SPORTS_BALL], verbose=False)[0].boxes
            dets[f] = np.c_[b.xyxy.cpu().numpy(), b.conf.cpu().numpy()]
        for u in (0.05, 0.1, 0.25, 0.5):
            ac, fa, n = puntuar(dets, verdades, u)
            print(f"{Path(m).stem:<16}{u:>10}{f'{ac} de {n}':>14}{fa / max(len(verdades), 1):>20.2f}")


def main(a):
    etiquetas, propuestas = leer_json(a.carpeta / "etiquetas.json"), leer_json(a.carpeta / "propuestas.json")
    if not etiquetas:
        raise SystemExit("Todavía no hay nada marcado: usa antes etiquetar_balon.py")
    if not a.solo_evaluar:
        from ultralytics import YOLO
        datos = a.carpeta / "recortes"
        cuenta = crear_recortes(a.carpeta, datos, etiquetas, propuestas)
        print("Recortes:", ", ".join(f"{p} {'con' if b else 'sin'} balón {n}" for (p, b), n in sorted(cuenta.items())))
        if not cuenta.get(("train", True)) or not cuenta.get(("val", True)):
            raise SystemExit("Faltan balones marcados para entrenar o validar: marca más imágenes")
        modelo = YOLO(a.base)
        nombres = "\n".join(f"  {i}: {n}" for i, n in modelo.names.items())
        (datos / "data.yaml").write_text(f"path: {datos.resolve().as_posix()}\ntrain: images/train\nval: images/val\nnames:\n{nombres}\n", encoding="utf-8")
        modelo.train(data=str(datos / "data.yaml"), epochs=a.epocas, patience=a.paciencia, imgsz=LADO, batch=16, freeze=a.congelar,
                     optimizer="AdamW", lr0=5e-4, lrf=0.05, warmup_epochs=1, mosaic=0.0, scale=0.25, translate=0.05, hsv_h=0.01, hsv_s=0.4,
                     hsv_v=0.3, fliplr=0.5, erasing=0.0, device="cpu", workers=2, seed=0, plots=False,
                     project=str(a.carpeta.resolve() / "entrenamiento"), name="balon", exist_ok=True)
        shutil.copy(modelo.trainer.best, a.salida)
        print(f"Modelo guardado: {a.salida}")
    evaluar([a.base, a.salida], a.carpeta, etiquetas)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Afina el detector de balón y lo compara con COCO")
    ap.add_argument("--carpeta", type=Path, default=BALON)
    ap.add_argument("--base", default=str(ROOT / "models" / "yolo11n.pt"))
    ap.add_argument("--salida", default=str(ROOT / "models" / "balon_partido.pt"))
    ap.add_argument("--epocas", type=int, default=40)
    ap.add_argument("--paciencia", type=int, default=12, help="Épocas sin mejorar antes de parar")
    ap.add_argument("--congelar", type=int, default=10, help="Capas iniciales que no se tocan (con pocas imágenes evita olvidar)")
    ap.add_argument("--solo-evaluar", action="store_true")
    main(ap.parse_args())
