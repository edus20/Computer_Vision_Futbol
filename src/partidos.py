"""Los partidos de la aplicación (app.py): guardarlos, analizarlos y convertirlos en un informe.

Cada partido es un JSON en data/partidos/ con el vídeo, los equipos y la lista de jugadas. Las jugadas empiezan
siendo las que detecta el programa y el usuario las confirma, corrige, borra o completa; el informe usa esa lista.
"""
import ctypes
import json
import os
import re
import subprocess
import sys
import threading
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

import informe
from eventos import EQUIPOS

ROOT = Path(__file__).resolve().parent.parent
PARTIDOS = ROOT / "data" / "partidos"
TIPOS = ("pase", "recuperacion", "tiro", "gol")
COLORES = {"rojo": "#c62f3f", "azul": "#2a5fc6", "blanco": "#e9ebec", "negro": "#26292b", "verde": "#1f8a3b",
           "amarillo": "#e8c92e", "naranja": "#e0701f", "morado": "#6a4ce2"}
TONO_DE = {"rojo": "rojo", "azul": "azul", "verde": "verde", "amarillo": "naranja", "naranja": "naranja", "morado": "morado"}
SIN_VENTANA = getattr(subprocess, "CREATE_NO_WINDOW", 0)
cerrojo = threading.RLock()


# ------------------------------------------------------------------ guardar y leer
def ruta(pid):
    if not re.fullmatch(r"[a-z0-9_]+", pid):
        raise KeyError(pid)
    return PARTIDOS / f"{pid}.json"


def leer(pid):
    try:
        return json.loads(ruta(pid).read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise KeyError(pid) from None


def guardar(p):
    PARTIDOS.mkdir(parents=True, exist_ok=True)
    tmp = ruta(p["id"]).with_suffix(".tmp")
    tmp.write_text(json.dumps(p, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(ruta(p["id"]))


def cambiar(pid, **campos):
    with cerrojo:
        p = leer(pid)
        p.update(campos)
        guardar(p)
        return p


def todos():
    ps = [leer(f.stem) for f in PARTIDOS.glob("*.json") if not f.stem.endswith("_campo")]
    return sorted(ps, key=lambda p: -p["creado"])


def ruta_campo(pid):
    return ruta(pid).with_name(f"{pid}_campo.json")


def crear(video, info):
    """Partido nuevo. Si ese vídeo ya tiene el campo señalado (otro partido, o calibrar_campo.py), se aprovecha."""
    pid = f"p{int(time.time() * 1000)}"
    anteriores = [ruta_campo(p["id"]) for p in todos() if p["video"] == str(video)] + [ROOT / "data" / f"{Path(video).stem}_calibracion.json"]
    p = dict(id=pid, creado=time.time(), video=str(video), **info, equipos=[dict(nombre="", color="rojo"), dict(nombre="", color="azul")],
             marcador="", ataca0=None, desde=0, hasta=info["duracion"], largo=105, ancho=68, estado="nuevo", error="",
             datos=pid, propio=True, jugadas=[])
    guardar(p)
    campo = next((c for c in anteriores if c.exists()), None)
    if campo:
        ruta_campo(pid).write_text(campo.read_text(encoding="utf-8"), encoding="utf-8")
    return p


def borrar(pid):
    """Quita el partido y los resultados que creó la aplicación. El vídeo nunca se toca."""
    p = leer(pid)
    if p["propio"]:
        out = ROOT / "outputs"
        partes = out / "crudo" / f"{pid}_partes"
        for f in [*(out / "csv").glob(f"{pid}_*"), *(out / "crudo").glob(f"{pid}.npz"), *partes.glob("*.npz")]:
            f.unlink()
        if partes.exists():
            partes.rmdir()
    for f in [*informe.INFORMES.glob(f"{pid}.*"), *PARTIDOS.glob(f"{pid}_foto_*.jpg"), ruta_campo(pid), ruta(pid)]:
        f.unlink(missing_ok=True)


# ------------------------------------------------------------------ datos del informe
def datos_informe(nombre):
    """informe.calcular, guardado en disco: leer las tablas de un partido entero lleva unos 20 s."""
    origen = [informe.CSV_DIR / f"{nombre}_{s}.csv" for s in ("detecciones", "ball_trajectory")]
    guardado = informe.CSV_DIR / f"{nombre}_informe.json"
    d = json.loads(guardado.read_text(encoding="utf-8")) if guardado.exists() else {}
    if d.get("version") != informe.VERSION or guardado.stat().st_mtime < max(o.stat().st_mtime for o in origen if o.exists()):
        guardado.write_text(json.dumps(informe.calcular(nombre), default=lambda o: o.tolist()), encoding="utf-8")
        d = json.loads(guardado.read_text(encoding="utf-8"))
    for k in ("calor", "tercio"):
        d[k] = {e: np.array(v, float) for e, v in d[k].items()}
    return d


def jugadas_iniciales(d):
    fps = d["meta"]["fps"]
    return [dict(id=f"a{i}", t=round(e["f0"] / fps, 2), fin=round(e["f1"] / fps, 2), auto=True, estado="",
                 tipo="pase" if e["tipo"] == "pase" else "recuperacion",
                 equipo=EQUIPOS.index(e["equipo_de"] if e["tipo"] == "pase" else e["equipo_a"]),
                 origen=e["origen"], destino=e["destino"]) for i, e in enumerate(d["evs"])]


def aplicar_jugadas(d, jugadas):
    """Los datos del informe con las jugadas tal como las ha dejado el usuario."""
    fps, evs = d["meta"]["fps"], []
    cuenta, metros = {e: Counter() for e in EQUIPOS}, defaultdict(list)
    for j in sorted(jugadas, key=lambda j: j["t"]):
        if j["estado"] == "no":
            continue
        suyo, otro = EQUIPOS[j["equipo"]], EQUIPOS[1 - j["equipo"]]
        o, de = j["origen"], j["destino"]
        ev = dict(f0=j["t"] * fps, f1=j["fin"] * fps, tipo=j["tipo"], equipo_de=suyo, equipo_a=suyo, origen=o, destino=de, distancia_m=None)
        if j["tipo"] == "recuperacion":
            ev.update(tipo="pérdida", equipo_de=otro)
            cuenta[otro]["perdidas"] += 1
            cuenta[suyo]["recuperaciones"] += 1
        elif j["tipo"] == "pase":
            cuenta[suyo]["pases"] += 1
        else:
            cuenta[suyo]["tiros"] += 1
            cuenta[suyo]["goles"] += j["tipo"] == "gol"
        if o and de and j["tipo"] in ("pase", "recuperacion"):
            ev["distancia_m"] = float(np.hypot(o[0] - de[0], o[1] - de[1]))
            if j["tipo"] == "pase":
                metros[suyo].append(ev["distancia_m"])
        evs.append(ev)
    auto = [j for j in jugadas if j["auto"]]
    revisadas, nuevas = sum(bool(j["estado"]) for j in auto), len(jugadas) - len(auto)
    rev = dict(auto=len(auto), revisadas=revisadas, nuevas=nuevas) if revisadas or nuevas else None
    return {**d, "evs": evs, "cuenta": cuenta, "metros": metros, "revision": rev}


def validar_jugada(v, p):
    """Una jugada enviada por la página, comprobada y con solo los campos conocidos."""
    def punto(q):
        return None if q is None else [round(min(max(float(q[0]), 0), p["largo"]), 1), round(min(max(float(q[1]), 0), p["ancho"]), 1)]
    if v["tipo"] not in TIPOS or v["equipo"] not in (0, 1) or v["estado"] not in ("", "ok", "no"):
        raise ValueError("jugada no válida")
    t = min(max(float(v["t"]), 0), p["duracion"])
    return dict(id=str(v["id"])[:40], t=round(t, 2), fin=round(max(t, float(v["fin"])), 2), tipo=v["tipo"], equipo=v["equipo"],
                estado=v["estado"], origen=punto(v["origen"]), destino=punto(v["destino"]))


def guardar_jugada(pid, v, quitar=False):
    with cerrojo:
        p = leer(pid)
        v = validar_jugada(v, p)
        antes = next((j for j in p["jugadas"] if j["id"] == v["id"]), None)
        resto = [j for j in p["jugadas"] if j["id"] != v["id"]]
        if quitar and not (antes and antes["auto"]):  # las del programa no se pierden: se marcan como "no"
            p["jugadas"] = resto
        else:
            v["auto"] = bool(antes and antes["auto"])
            p["jugadas"] = sorted([*resto, {**v, "estado": "no"} if quitar else v], key=lambda j: j["t"])
        guardar(p)
        return p


def nombres(p):
    return {e: q["nombre"] or f"Equipo {q['color']}" for e, q in zip(EQUIPOS, p["equipos"])}


def tonos(p):
    t = [TONO_DE.get(q["color"]) for q in p["equipos"]]
    for i in (0, 1):  # blanco y negro no se verían en el informe: se les da un color que no use el rival
        if t[i] is None or (i and t[1] == t[0]):
            t[i] = next(x for x in ("azul", "naranja", "verde") if x != t[1 - i])
    return t


def escribir_informe(pid):
    p = leer(pid)
    d = aplicar_jugadas(datos_informe(p["datos"]), p["jugadas"])
    nom = nombres(p)
    html = informe.pagina(d, nom, [informe.TONOS[t] for t in tonos(p)], " – ".join(nom.values()), p["marcador"], p["ataca0"])
    informe.INFORMES.mkdir(parents=True, exist_ok=True)
    out = informe.INFORMES / f"{pid}.html"
    out.write_text(html, encoding="utf-8")
    return out


def ordenar_equipos(equipos, medidos):
    """El análisis llama equipo 0 al más rojizo. Aquí se decide cuál es cada uno por el color que indicó el usuario."""
    def lab(h):
        r, g, b = (int(h[i:i + 2], 16) / 255 for i in (1, 3, 5))
        return np.array([0.3 * (r + g + b) / 3, r - g, (r + g) / 2 - b])  # el brillo cuenta poco: cambia con la luz
    c, m = [lab(COLORES[q["color"]]) for q in equipos], [lab(medidos[e]) for e in EQUIPOS]
    recto = np.linalg.norm(c[0] - m[0]) + np.linalg.norm(c[1] - m[1])
    cruzado = np.linalg.norm(c[0] - m[1]) + np.linalg.norm(c[1] - m[0])
    return equipos if recto <= cruzado else equipos[::-1]


# ------------------------------------------------------------------ análisis
def no_dormir(activo):
    if sys.platform == "win32":  # que el ordenador no se suspenda a mitad del partido
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | (1 if activo else 0))


class Analisis:
    """El análisis en marcha (solo uno a la vez). Si se corta, al repetirlo sigue por donde iba."""

    def __init__(self):
        self.pid, self.proceso, self.parar, self.avance = None, None, False, {}

    def empezar(self, pid):
        with cerrojo:
            if self.pid:
                raise ValueError("Ya hay otro partido analizándose. Espera a que termine o páralo.")
            self.pid, self.parar = pid, False
            self.avance = dict(parte=0.0, quedan=None, fase="Preparando el vídeo")
            cambiar(pid, estado="analizando", error="")
        threading.Thread(target=self._todo, args=(pid,), daemon=True).start()

    def detener(self):
        self.parar = True
        if self.proceso:
            self.proceso.terminate()

    def _correr(self, orden, linea):
        self.proceso = subprocess.Popen([sys.executable.replace("pythonw", "python"), "-u", *map(str, orden)], cwd=ROOT, stdout=subprocess.PIPE,
                                        stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace", creationflags=SIN_VENTANA,
                                        env={**os.environ, "PYTHONIOENCODING": "utf-8"})
        if self.parar:
            self.proceso.terminate()
        ultimas = []
        for s in self.proceso.stdout:
            linea(s)
            ultimas = [*ultimas, s.rstrip()][-15:]
        if self.proceso.wait():
            (PARTIDOS / "ultimo_error.txt").write_text("\n".join(ultimas), encoding="utf-8")
            raise RuntimeError(next((u for u in reversed(ultimas) if u.strip()), "El análisis se cerró sin dar explicación"))

    def _linea(self, s):
        if m := re.search(r"Se reanuda: (\d+) de (\d+)", s):
            self.avance["hecho"] = int(m[1]) / int(m[2])
        elif m := re.search(r"(\d+)/(\d+) frames, .*quedan ([\d.]+) min", s):
            h = self.avance.get("hecho", 0)
            self.avance.update(parte=0.97 * (h + (1 - h) * int(m[1]) / int(m[2])), quedan=float(m[3]), fase="Buscando jugadores y balón")
        elif s.startswith("Detección:") or s.startswith("Reutilizando"):
            self.avance.update(parte=0.97, quedan=None, fase="Separando los equipos")

    def _todo(self, pid):
        no_dormir(True)
        try:
            p = leer(pid)
            campo, balon = ruta_campo(pid), ROOT / "models" / "balon_partido.pt"
            orden = [ROOT / "src" / "detector.py", "--source", p["video"], "--target", f"{pid}.mp4", "--sin-video", "--calibracion", campo,
                     "--start-seconds", p["desde"], "--max-seconds", p["hasta"] - p["desde"]]
            self._correr(orden + (["--ball-model", balon] if balon.exists() else []), self._linea)
            self.avance.update(parte=0.98, fase="Siguiendo el balón")
            self._correr([ROOT / "src" / "ball_trajectory.py", "--candidates", informe.CSV_DIR / f"{pid}_ball_candidates.csv", "--calibracion", campo], lambda s: None)
            self.avance.update(parte=0.99, fase="Preparando el informe")
            d = datos_informe(pid)
            with cerrojo:
                p = leer(pid)
                manuales = [j for j in p["jugadas"] if not j["auto"]]
                cambiar(pid, estado="listo", equipos=ordenar_equipos(p["equipos"], d["meta"]["colores"]),
                        jugadas=sorted(jugadas_iniciales(d) + manuales, key=lambda j: j["t"]))
        except (Exception, SystemExit) as e:  # noqa: BLE001 - cualquier fallo se enseña en la página
            cambiar(pid, estado="parado" if self.parar else "error", error="" if self.parar else str(e))
        finally:
            no_dormir(False)
            self.pid = self.proceso = None


analisis = Analisis()


def recuperar_cortados():
    """Al abrir la aplicación: lo que figura 'analizando' se quedó a medias al cerrarla."""
    for p in todos():
        if p["estado"] == "analizando" and analisis.pid != p["id"]:
            cambiar(p["id"], estado="parado")
