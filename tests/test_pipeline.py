"""Pruebas rápidas con datos sintéticos (no necesitan vídeo ni modelos).

    python -m unittest discover tests
"""
import csv
import json
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from collections import Counter
from pathlib import Path
from unittest import mock

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import app
import desglose
import entrenar_balon
import etiquetar_balon
import informe
import partidos
from ball_trajectory import remove_static
from detector import pistas_balon, vista_central, visibilidad
from campo import Campo
from equipos import OTHER, equipo_por_track
from eventos import EQUIPOS, Control, controles, eventos, hay_toque, poseedor_por_frame
from extraccion import CAMPOS, clases_balon, extraer
from seguimiento import seguir, tapadas

SIN_H = np.full((3, 3), np.nan)


def cruce(roles=(0, 1), n=60):
    """Dos personas que caminan en sentidos opuestos y se cruzan; roles = color de camiseta de cada una."""
    cajas, indice, rol, color = [], [], [], []
    for i in range(n):
        for k, x in enumerate((100 + 8 * i, 100 + 8 * (n - i))):
            cajas.append((x, 100, x + 40, 200, 0.9))
            indice.append(i)
            rol.append(roles[k])
            color.append((50, 170, 135) if roles[k] == 0 else (60, 132, 110))
    H = np.repeat(SIN_H[None], n, 0)
    return np.arange(n) * 2, np.array(indice), np.array(cajas, float), H, np.array(color, float), np.array(rol)


class Seguimiento(unittest.TestCase):
    def test_cruce_de_rivales_no_mezcla_equipos(self):
        datos = cruce()
        ids = seguir(*datos, fps=60)
        for t in set(ids[ids >= 0]):
            self.assertEqual(len(set(datos[5][ids == t])), 1, "un track tiene camisetas de los dos equipos")
        self.assertLessEqual(len(set(ids[ids >= 0])), 4)

    def test_persona_quieta_un_solo_track_con_hueco(self):
        f, i, c, H, col, r = cruce((0, 0))
        c[:, [0, 2]] = (100, 140)
        solo = np.arange(0, len(i), 2)
        solo = solo[(i[solo] < 20) | (i[solo] > 30)]  # sin detectar durante 0,35 s
        ids = seguir(f, i[solo], c[solo], H, col[solo], r[solo], fps=60)
        self.assertEqual(set(ids), {1})

    def test_tapadas(self):
        c = np.array([(100, 100, 140, 200, 1), (105, 110, 145, 215, 1), (400, 100, 440, 200, 1)], float)
        self.assertEqual(tapadas(c).tolist(), [True, False, False])


class Equipos(unittest.TestCase):
    def test_no_jugadores(self):
        ids = np.repeat([1, 2, 3, 4], 10)
        roles = np.array([0] * 10 + [0] * 6 + [OTHER] * 4 + [1] * 10 + [1] * 10)
        cajas = np.tile((0, 0, 40, 100, 0.9), (40, 1)).astype(float)
        cajas[20:30, 3] = 1080
        metros = np.tile((50.0, 30.0), (40, 1))
        metros[30:, 1] = -1.5
        eq, motivo = equipo_por_track(ids, roles, np.ones(40, bool), cajas, metros, 1080, Campo(105, 68))
        self.assertEqual(eq, {1: 0, 2: OTHER, 3: OTHER, 4: OTHER})
        self.assertEqual(set(motivo), {2, 3, 4})


class Balon(unittest.TestCase):
    def test_clases_de_un_modelo_propio(self):
        self.assertEqual(clases_balon({0: "person", 32: "sports ball"}), [32])  # afinado desde COCO: sin personas
        self.assertIsNone(clases_balon({0: "ball"}))

    def test_farola_quieta_aunque_gire_la_camara(self):
        n = 60
        H, balon = [], []
        for i in range(n):
            H.append(np.array([[1, 0, 10.0 * i], [0, 1, 0], [0, 0, 1]]))  # la cámara gira 10 px por frame
            balon += [(1500 - 10 * i, 50, 1510 - 10 * i, 60, 0.6), (300 + 9 * i, 500, 310 + 9 * i, 510, 0.3)]
        d = dict(frame=np.arange(n) * 2, H=np.array(H), balon=np.array(balon, float), balon_i=np.repeat(np.arange(n), 2),
                 personas=np.zeros((0, 5)), persona_i=np.zeros(0, int))
        quieta, _ = pistas_balon(d, 60, (1920, 1080))
        self.assertTrue(quieta[::2].all())
        self.assertFalse(quieta[1::2].any())


class PartidoLargo(unittest.TestCase):
    def test_solo_es_fijo_lo_que_se_repite_seguido(self):
        cands = {f: [(500, 500)] for f in range(0, 180_000, 200)}  # el balón pasa por ahí 900 veces, espaciadas
        cands |= {f: [(900, 900)] for f in range(1, 1201, 2)}      # un foco: 20 s seguidos
        quedan = remove_static(cands, 180_000, 600, paso=2, ventana=7200)[0]
        self.assertEqual({c for v in quedan.values() for c in v}, {(500, 500)})

    def test_vista_central(self):
        def giro(grados):
            a, K = np.radians(grados), np.array([[1500, 0, 960], [0, 1500, 540], [0, 0, 1.0]])
            R = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
            return K @ R @ np.linalg.inv(K)
        H = np.array([np.full((3, 3), np.nan)] + [giro(g) for g in range(-30, 31, 2)])
        self.assertAlmostEqual(vista_central(H, (1920, 1080)), 16, delta=1)
        self.assertIsNone(vista_central(H[:1], (1920, 1080)))


class Eventos(unittest.TestCase):
    def test_pase_y_perdida(self):
        p = {}
        for f0, j, e, x in ((0, 1, EQUIPOS[0], 10), (100, 2, EQUIPOS[0], 25), (200, 3, EQUIPOS[1], 40)):
            for f in range(f0, f0 + 40):
                p[f] = (j, e, 0.1, (x, 30.0))
        evs = eventos(controles(p, 60), {f: (0, 0) for f in range(300)}, 60)
        self.assertEqual([e["tipo"] for e in evs], ["pase", "pérdida"])
        self.assertAlmostEqual(evs[0]["distancia_m"], 15)

    def test_pasar_cerca_no_es_tocar(self):
        c = Control(1, EQUIPOS[0], 60, 78, None, None)
        recto = {f: (10 + 8 * f / 60, 30.0, 0.9) for f in range(30, 110, 2)}
        parada = {f: (10 + 8 * min(f, 68) / 60, 30.0, 0.9) for f in range(30, 110, 2)}
        self.assertFalse(hay_toque(c, recto, 60))
        self.assertTrue(hay_toque(c, parada, 60))
        # Una bota tomada por balón: nunca se ve con seguridad
        self.assertFalse(hay_toque(c, {f: (*v[:2], 0.2) for f, v in parada.items()}, 60))

    def test_rival_tapado_no_se_asigna(self):
        a, b = (1, EQUIPOS[0], (100, 100, 150, 200), None), (2, EQUIPOS[1], (110, 90, 160, 190), None)
        lejos = (2, EQUIPOS[1], (400, 90, 450, 190), None)
        self.assertEqual(poseedor_por_frame({0: [a, lejos]}, {0: (125, 200)})[0][0], 1)
        self.assertEqual(poseedor_por_frame({0: [a, b]}, {0: (110, 205)}), {})

    def test_descarta_un_balon_imposible(self):
        p = {f: (1 + (f >= 40), EQUIPOS[0], 0.1, (10.0 + 40 * (f >= 40), 30.0)) for f in range(80)}  # 40 m en un frame
        self.assertEqual(eventos(controles(p, 60), {f: (0, 0) for f in range(80)}, 60), [])


class Informe(unittest.TestCase):
    def test_visibilidad(self):
        H = np.diag([0.05, 0.05, 1.0])  # imagen de 1000x1000 px que cubre 50 x 50 m
        v = visibilidad(H[None], Campo(105, 68), (1000, 1000))
        self.assertEqual(v[0, 0], 1)
        self.assertEqual(v[-1, -1], 0)

    def test_genera_html_y_escapa_nombres(self):
        num = lambda x: str(x).replace(".", ",")
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            meta = dict(fps=30, paso=1, inicio_s=0, fin_s=5, campo=dict(largo=105, ancho=68), visibilidad=np.ones((17, 21)).tolist(),
                        colores=dict(equipo_0="#bf6271", equipo_1="#989bbb"))
            (base / "x_meta.json").write_text(json.dumps(meta), encoding="utf-8")
            tablas = dict(detecciones=[["frame", "tiempo_s", "jugador_id", "equipo", "x1", "y1", "x2", "y2", "campo_x_m", "campo_y_m"]],
                          ball_trajectory=[["frame", "x", "y"]], frames=[["frame", "homografía"]])
            for f in range(150):
                for j, x in ((1, 100), (2, 500)):
                    tablas["detecciones"].append([f, num(f / 30), j, EQUIPOS[0], x, 100, x + 40, 200, num(x / 20), 30])
                tablas["detecciones"].append([f, num(f / 30), 9, "otros", 900, 100, 940, 1080, 45, 30])
                tablas["ball_trajectory"].append([f, 120 if f < 50 else 520, 200] if not 50 <= f < 75 else [f, 370, 0])
                tablas["frames"].append([f, "anclado"])
            for k, filas in tablas.items():
                with open(base / f"x_{k}.csv", "w", newline="", encoding="utf-8-sig") as fh:
                    csv.writer(fh, delimiter=";").writerows(filas)
            d = informe.calcular("x", base)
            self.assertEqual(d["cuenta"][EQUIPOS[0]]["pases"], 1)
            html = informe.pagina(d, dict(zip(EQUIPOS, ("<b>A", "B"))), [informe.TONOS["rojo"], informe.TONOS["azul"]], "T")
            self.assertIn("&lt;b&gt;A", html)
            self.assertNotIn("<b>A", html)
            self.assertNotIn('class="pos"', html)  # con 5 s de datos no se afirma quién dominó


class Desglose(unittest.TestCase):
    """Un campo de 105 x 68 en el que el equipo 0 defiende la derecha, así que ataca hacia la izquierda."""

    def partido(self, x0=65, x1=45, n=300, portero=EQUIPOS[0]):
        def frame():
            v = [(j, EQUIPOS[0], None, (x0 + j, 20 + 5 * j)) for j in range(5)]
            v += [(10 + j, EQUIPOS[1], None, (x1 + j, 20 + 5 * j)) for j in range(5)]
            return v + [(99, portero, None, (4, 34))]  # el portero del equipo 1, con la ropa parecida a la del 0
        return {f: frame() for f in range(n)}

    def test_portero_con_ropa_del_rival(self):
        j = self.partido()
        self.assertEqual(desglose.ataque_inferido(j), "izq")
        limpio = desglose.quitar_porteros(j, "izq", 105, 68)
        self.assertEqual({e for p, e, *_ in limpio[0] if p == 99}, {"otros"})
        self.assertEqual(sum(e in EQUIPOS for _, e, *_ in limpio[0]), 10)
        # Un atacante que solo pasa un momento por allí sigue en su equipo
        j = {f: [q for q in v if q[0] != 99 or f < 5] for f, v in self.partido().items()}
        self.assertEqual(desglose.quitar_porteros(j, "izq", 105, 68), j)

    def test_sin_direccion_clara_no_se_inventa(self):
        self.assertIsNone(desglose.ataque_inferido(self.partido(x0=50, x1=50, portero="otros")))
        self.assertIsNone(desglose.ataque_inferido({}))
        self.assertEqual(desglose.llegadas({}, {0: (5, 34, 0.9)}, lambda f: False, 30, 1, None, 105, 68), [])

    def test_zona_empuje_y_racha(self):
        z = desglose.zona_de_juego(self.partido(x0=20, x1=20, portero="otros"), lambda f: f >= 240, 30, 0, 10)
        self.assertEqual(z, [22.0] * 8 + [None] * 2)
        self.assertIsNone(desglose.tercios_de_juego(z, 105))  # 8 segundos no bastan
        np.testing.assert_allclose(desglose.tercios_de_juego([10] * 30 + [50] * 60 + [100] * 30, 105), [0.25, 0.5, 0.25])
        self.assertEqual(desglose.empuje([62.5] * 4 + [None] * 4, 105, 4), [10.0, None])
        self.assertEqual(desglose.mejor_racha([1, 1, None, 1, 1, 1, -1], 1), (3, 5))
        self.assertIsNone(desglose.mejor_racha([1, 1, -1], -1))

    def test_llegadas_al_area(self):
        fuera, dentro = self.partido(x1=30, portero="otros"), self.partido(x0=12, x1=12, portero="otros")
        balon = {f: (8, 34, 0.9) for f in (*range(0, 30), *range(60, 90))}
        ver = lambda j, parado=False: desglose.llegadas(j, balon, lambda f: parado, 30, 1, "izq", 105, 68)
        self.assertEqual([(q["t"], q["lado"]) for q in ver(dentro)], [(0, "izq")])  # separadas 1 s: es la misma
        self.assertEqual(ver(fuera), [])  # balón en el área sin atacantes: saque de puerta
        self.assertEqual(ver(dentro, parado=True), [])

    def test_sentido_y_zona_segun_a_donde_ataca(self):
        self.assertEqual([desglose.sentido((50, 30), p, True) for p in ((70, 35), (30, 35), (52, 60))], ["adelante", "atras", "lateral"])
        self.assertEqual(desglose.sentido((50, 30), (70, 35), False), "atras")
        self.assertEqual([desglose.zona_propia(x, 105, True) for x in (0, 50, 105)], [0, 1, 2])
        self.assertEqual(desglose.zona_propia(5, 105, False), 2)

    def test_informe_con_y_sin_desglose(self):
        ev = dict(f0=300, f1=330, tipo="pase", equipo_de=EQUIPOS[0], equipo_a=EQUIPOS[0], origen=[60, 30], destino=[40, 30], distancia_m=20.0)
        d = dict(meta=dict(fps=30), L=105, A=68, evs=[ev, dict(ev, f0=900, tipo="gol")], tramos=[[EQUIPOS[0], 1, 9]], ataca0="izq",
                 zona=[20.0] * 1500 + [None] * 300, llegadas=[dict(t=40, fin=42, lado="izq")], calor={e: np.full((17, 21), 0.1) for e in EQUIPOS},
                 tercio={e: np.ones(3) for e in EQUIPOS}, cuenta={e: Counter(pases=1) for e in EQUIPOS}, metros=dict.fromkeys(EQUIPOS, [20.0]),
                 pos_s=dict.fromkeys(EQUIPOS, 90), pct=dict.fromkeys(EQUIPOS, 50), larga=dict.fromkeys(EQUIPOS, 8), t0=0, t1=1800,
                 calidad=dict(calibrado=1, balon=1, asignado=1, visibles=dict.fromkeys(EQUIPOS, 6)))
        ver = lambda **k: informe.pagina({**d, **k}, dict(zip(EQUIPOS, ("<b>A", "B"))), [informe.TONOS["rojo"], informe.TONOS["azul"]], "T")
        html = ver()
        self.assertNotIn("<b>A", html)
        for t in ("&lt;b&gt;A jugó más cerca del área rival", "Quién empujó en cada momento", "Tramo a tramo", "Gol de", "Hacia dónde pasó", "Para volver a ver"):
            self.assertIn(t, html)
        html = ver(ataca0=None, llegadas=[])  # sin saber hacia dónde ataca cada uno, no se habla de ataque ni defensa
        for t in ("Quién empujó en cada momento", "Tramo a tramo", "Hacia dónde pasó", "tercio de ataque"):
            self.assertNotIn(t, html)


class Etiquetado(unittest.TestCase):
    def test_servidor_guarda_clic_propuesta_y_no(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            (base / "img").mkdir()
            for f in ("000100", "000200", "000200_b"):
                (base / "img" / f"{f}.jpg").write_bytes(b"x")
            (base / "propuestas.json").write_text(json.dumps({"000100": [[100, 100, 112, 112, 0.6]]}))
            (base / "lote.json").write_text('["000200"]')
            for todas, esperadas in ((False, 1), (True, 2)):
                servidor, n = etiquetar_balon.crear_servidor(base, todas=todas)
                self.assertEqual(n, esperadas)
                if not todas:
                    servidor.server_close()
            threading.Thread(target=servidor.serve_forever, daemon=True).start()
            url = f"http://127.0.0.1:{servidor.server_port}"

            def envia(frame, v, tipo="application/json"):
                r = urllib.request.Request(url + "/guardar", json.dumps(dict(frame=frame, etiqueta=v)).encode(), {"Content-Type": tipo})
                return json.loads(urllib.request.urlopen(r).read())["etiqueta"]
            try:
                self.assertEqual(envia("000100", [105, 104]), [100, 100, 112, 112])  # usa la caja de la propuesta
                self.assertEqual(envia("000100", [500, 300]), [494, 294, 506, 306])  # tamaño típico
                self.assertEqual(envia("000200", "no"), "no")
                for malo in (("999", "no"), ("000200", "hola"), ("000200", "no", "text/plain")):
                    with self.assertRaises(urllib.error.HTTPError):
                        envia(*malo)
                self.assertEqual(json.loads((base / "etiquetas.json").read_text()), {"000100": [494, 294, 506, 306], "000200": "no"})
            finally:
                servidor.shutdown()
                servidor.server_close()


class Entrenamiento(unittest.TestCase):
    def test_recorte_y_etiqueta(self):
        for c in ((5, 5), (960, 540), (1915, 1075)):
            x0, y0 = entrenar_balon.recorte(c, (1920, 1080))
            self.assertTrue(0 <= x0 <= 1280 and 0 <= y0 <= 440)
            self.assertTrue(x0 <= c[0] <= x0 + 640 and y0 <= c[1] <= y0 + 640)
        self.assertEqual(entrenar_balon.etiqueta_yolo((110, 210, 126, 226), 100, 200).split()[:2], ["32", "0.028125"])
        self.assertIsNone(entrenar_balon.etiqueta_yolo((95, 210, 111, 226), 100, 200))

    def test_puntuar(self):
        v = {"1": [100, 100, 110, 110], "2": "no"}
        d = {"1": np.array([[101, 101, 111, 111, 0.9], [100, 100, 110, 110, 0.5], [500, 500, 510, 510, 0.05]]), "2": np.array([[1, 1, 9, 9, 0.3]])}
        self.assertEqual(entrenar_balon.puntuar(d, v, 0.1), (1, 2, 1))


class Extraccion(unittest.TestCase):
    def test_se_reanuda_tras_un_corte(self):
        with tempfile.TemporaryDirectory() as tmp:
            video = str(Path(tmp, "v.avi"))
            w = cv2.VideoWriter(video, cv2.VideoWriter_fourcc(*"MJPG"), 30, (64, 64))
            for i in range(50):
                w.write(np.full((64, 64, 3), i * 5, np.uint8))
            w.release()
            vistos = []

            def detectar(frame, corte=None):
                vistos.append(round(frame.mean() / 5))
                if len(vistos) == corte:
                    raise RuntimeError("corte")
                k = vistos[-1] % 3  # número de cajas distinto en cada frame, también ninguna
                return np.full((k, 5), vistos[-1], float), np.full((k // 2, 5), vistos[-1], float)

            entero = extraer(video, Path(tmp, "a.npz"), detectar, 4, 47, 2, bloque=5)
            self.assertEqual(list(entero["frame"]), list(range(4, 47, 2)))
            vistos.clear()
            with self.assertRaises(RuntimeError):
                extraer(video, Path(tmp, "b.npz"), lambda f: detectar(f, 13), 4, 47, 2, bloque=5)
            Path(tmp, "b_partes", "0000014.npz").write_bytes(b"PK a medias")  # el 2.º bloque quedó corrupto
            vistos.clear()
            reanudado = extraer(video, Path(tmp, "b.npz"), detectar, 4, 47, 2, bloque=5)
            self.assertEqual(vistos, list(range(14, 47, 2)))  # el 1.º no se repite
            for k in CAMPOS:
                np.testing.assert_array_equal(entero[k], reanudado[k])
            self.assertFalse(Path(tmp, "b_partes").exists())


class Aplicacion(unittest.TestCase):
    """La aplicación, con un vídeo sintético y sin analizar nada de verdad."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        for m in (mock.patch.object(partidos, "PARTIDOS", self.tmp / "partidos"), mock.patch.object(partidos, "ROOT", self.tmp),
                  mock.patch.object(informe, "INFORMES", self.tmp / "informes"), mock.patch.object(informe, "CSV_DIR", self.tmp)):
            m.start()
            self.addCleanup(m.stop)
        w = cv2.VideoWriter(str(self.tmp / "v.avi"), cv2.VideoWriter_fourcc(*"MJPG"), 10, (320, 180))
        for i in range(100):
            w.write(np.full((180, 320, 3), i, np.uint8))
        w.release()
        self.servidor = app.ThreadingHTTPServer(("127.0.0.1", 0), app.Peticion)
        threading.Thread(target=self.servidor.serve_forever, daemon=True).start()
        self.addCleanup(self.servidor.server_close)
        self.addCleanup(self.servidor.shutdown)
        self.id = self.pide("api/nuevo", dict(video=str(self.tmp / "v.avi")))["id"]

    def pide(self, ruta, d=None, **cab):
        r = urllib.request.Request(f"http://127.0.0.1:{self.servidor.server_port}/{ruta}", None if d is None else json.dumps(d).encode(),
                                   {**({"Content-Type": "application/json"} if d is not None else {}), **cab})
        with urllib.request.urlopen(r) as f:
            cuerpo = f.read()
            return json.loads(cuerpo) if f.headers["Content-Type"] == "application/json" else cuerpo

    def falla(self, codigo, *a, **k):
        with self.assertRaises(urllib.error.HTTPError) as e:
            self.pide(*a, **k)
        self.assertEqual(e.exception.code, codigo)
        e.exception.close()

    def test_senalar_el_campo(self):
        H = np.array([[0.4, 0.05, -10], [0.0, 0.9, -40], [0.0, 0.004, 1]])  # imagen -> campo
        inv, puntos = np.linalg.inv(H), []
        claves = self.pide(f"api/p/{self.id}")["claves"]
        for k in ("centro", "medio banda sup", "area izq frontal sup", "area izq frontal inf", "area der frontal inf"):
            x, y, z = inv @ [*claves[k], 1]
            puntos.append(dict(nombre=k, x=x / z / 320, y=y / z / 180))
        ruta = f"api/p/{self.id}/calibrar"
        self.assertFalse(self.pide(ruta, dict(t=2, puntos=puntos[:3]))["ok"])
        self.assertFalse(self.pide(ruta, dict(t=2, puntos=[p for p in puntos if "izq" not in p["nombre"]] + puntos[:1]))["ok"])
        self.falla(400, f"api/p/{self.id}/analizar", {})  # sin campo no se analiza
        r = self.pide(ruta, dict(t=2, puntos=puntos, guardar=True))
        self.assertLess(max(r["errores"]), 0.05)
        self.assertEqual(self.pide(f"api/p/{self.id}")["vistas"], [2.0])
        # Otro partido del mismo vídeo aprovecha el campo; con un punto muy desviado no deja guardar
        self.assertEqual(self.pide(f"api/p/{self.pide('api/nuevo', dict(video=str(self.tmp / 'v.avi')))['id']}")["vistas"], [2.0])
        puntos[0]["x"] += 0.3
        self.falla(400, ruta, dict(t=2, puntos=puntos, guardar=True))

    def test_jugadas_y_borrado(self):
        partidos.cambiar(self.id, jugadas=[dict(id="a0", t=3, fin=4, auto=True, estado="", tipo="pase", equipo=0, origen=[10, 10], destino=[20, 10])])
        j = dict(id="a0", t=3, fin=4, estado="", tipo="pase", equipo=0, origen=[10, 10], destino=[20, 10])
        ruta = f"api/p/{self.id}/jugada"
        self.assertEqual(self.pide(ruta, dict(jugada=j, quitar=True))["jugadas"][0]["estado"], "no")  # la del programa se conserva
        nueva = dict(id="m1", t=5, fin=5, estado="ok", tipo="gol", equipo=1, origen=None, destino=None)
        self.assertEqual(len(self.pide(ruta, dict(jugada=nueva))["jugadas"]), 2)
        self.assertEqual(len(self.pide(ruta, dict(jugada=nueva, quitar=True))["jugadas"]), 1)
        self.falla(400, ruta, dict(jugada={**nueva, "tipo": "x"}))
        self.falla(400, f"api/p/{self.id}/editar", dict(video="C:/otro.mp4"))
        self.pide(f"api/p/{self.id}/borrar", {})
        self.falla(404, f"api/p/{self.id}")
        self.assertTrue((self.tmp / "v.avi").exists())

    def test_solo_atiende_a_su_pagina_y_sirve_trozos_de_video(self):
        self.falla(403, "api/partidos", Host="otra.web")
        self.falla(415, "api/nuevo", dict(video="x"), **{"Content-Type": "text/plain"})
        self.falla(400, "api/nuevo", dict(video=__file__))
        datos = (self.tmp / "v.avi").read_bytes()
        self.assertEqual(self.pide(f"api/p/{self.id}/video", Range="bytes=5-14"), datos[5:15])
        self.assertEqual(self.pide(f"api/p/{self.id}/video", Range=f"bytes={len(datos) - 3}-"), datos[-3:])
        self.falla(416, f"api/p/{self.id}/video", Range=f"bytes={len(datos)}-")

    def test_un_fallo_del_analisis_se_cuenta_y_no_bloquea(self):
        a = partidos.Analisis()
        with mock.patch.object(a, "_correr", side_effect=RuntimeError("disco lleno")), mock.patch.object(partidos, "no_dormir"):
            a.empezar(self.id)
            for _ in range(100):
                if not a.pid:
                    break
                time.sleep(0.02)
        p = partidos.leer(self.id)
        self.assertEqual((p["estado"], p["error"], a.pid), ("error", "disco lleno", None))
        a.avance = {}
        a._linea("Se reanuda: 1 de 2 bloques ya estaban hechos")
        a._linea("  300/600 frames, 170 ms por frame, quedan 2.5 min")
        self.assertAlmostEqual(a.avance["parte"], 0.97 * 0.75)

    def test_correcciones_en_los_datos_del_informe(self):
        d = dict(meta=dict(fps=10))
        j = dict(fin=1, origen=[0, 0], destino=[3, 4], auto=True, estado="ok")
        r = partidos.aplicar_jugadas(d, [dict(j, t=4, tipo="pase", equipo=0), dict(j, t=2, tipo="recuperacion", equipo=0), dict(j, t=3, tipo="pase", equipo=1, estado="no"),
                                         dict(j, t=5, tipo="gol", equipo=1, auto=False, origen=None, destino=None)])
        a, b = EQUIPOS
        self.assertEqual([e["tipo"] for e in r["evs"]], ["pérdida", "pase", "gol"])
        self.assertEqual((r["cuenta"][a]["pases"], r["cuenta"][a]["recuperaciones"], r["cuenta"][b]["perdidas"], r["cuenta"][b]["pases"]), (1, 1, 1, 0))
        self.assertEqual((r["cuenta"][b]["tiros"], r["cuenta"][b]["goles"], r["metros"][a]), (1, 1, [5.0]))
        self.assertEqual(r["revision"], dict(auto=3, revisadas=3, nuevas=1))
        # El usuario escribe primero el azul: se recoloca, porque el equipo 0 es siempre el más rojizo
        eq = [dict(nombre="A", color="blanco"), dict(nombre="B", color="rojo")]
        self.assertEqual([q["nombre"] for q in partidos.ordenar_equipos(eq, dict(zip(EQUIPOS, ("#bf6271", "#989bbb"))))], ["B", "A"])


if __name__ == "__main__":
    unittest.main()
