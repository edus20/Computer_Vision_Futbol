"""Informe del partido: un HTML con gráficos, listo para abrir, imprimir o guardar en PDF.

Reúne lo que producen detector.py y ball_trajectory.py, calcula posesión, pases y pérdidas (eventos.py)
y lo presenta por equipos. No incluye imágenes de personas. El archivo no depende de internet.

Uso (desde la raíz del proyecto):
    python src/informe.py --nombre partido
    python src/informe.py --nombre partido --equipo0 "Rojos CF" --equipo1 "Azules CF" --pdf

--nombre es el de los archivos de outputs/csv/ (<nombre>_detecciones.csv, etc.). Equipo 0 es siempre el de
camiseta más rojiza. Con --ataca0 izq|der (hacia dónde ataca el equipo 0 en el plano) las zonas se llaman
"defensa / medio / ataque".
"""
import argparse
import colorsys
import csv
import json
import shutil
import subprocess
import time
from collections import Counter, defaultdict
from html import escape
from pathlib import Path

import numpy as np

from eventos import EQUIPOS, analizar, posesion

ROOT = Path(__file__).resolve().parent.parent
CSV_DIR = ROOT / "outputs" / "csv"
INFORMES = ROOT / "outputs" / "informes"

# Tonos comprobados (contraste y daltonismo) para pintar cada equipo con el color más parecido al real:
# (claro, oscuro)
TONOS = {
    "rojo": ("#d6304a", "#e5566b"),
    "azul": ("#2a6fd6", "#4a8df0"),
    "naranja": ("#d9601f", "#e76624"),
    "verde": ("#008a17", "#0aac23"),
    "morado": ("#6a4ce2", "#9887ef"),
}


# ------------------------------------------------------------------ datos
def nombre_tono(hex_color):
    r, g, b = (int(hex_color[i:i + 2], 16) / 255 for i in (1, 3, 5))
    h = colorsys.rgb_to_hsv(r, g, b)[0] * 360
    for limite, tono in ((18, "rojo"), (70, "naranja"), (170, "verde"), (262, "azul"), (300, "morado"), (361, "rojo")):
        if h < limite:
            return tono


def calcular(nombre, csv_dir=CSV_DIR):
    base = Path(csv_dir)
    falta = [s for s in ("detecciones", "ball_trajectory", "meta") if not list(base.glob(f"{nombre}_{s}.*"))]
    if falta:
        raise SystemExit(f"Faltan datos de '{nombre}' en {base} ({', '.join(falta)}): ejecuta antes detector.py "
                         "(con --calibracion) y ball_trajectory.py")
    meta = json.loads((base / f"{nombre}_meta.json").read_text(encoding="utf-8"))
    if not meta["campo"]:
        raise SystemExit("El informe necesita posiciones en metros: ejecuta detector.py con --calibracion")
    fps, paso = meta["fps"], meta["paso"]
    L, A = meta["campo"]["largo"], meta["campo"]["ancho"]
    jugadores, _, balon, poseedor, ctrl, evs = analizar(base / f"{nombre}_detecciones.csv", base / f"{nombre}_ball_trajectory.csv")
    evs = [e for e in evs if e["tipo"] != "desconocido"]
    pos = posesion(ctrl, fps)

    vis = np.array(meta["visibilidad"])
    ny, nx = vis.shape
    with open(base / f"{nombre}_frames.csv", encoding="utf-8-sig") as fh:
        frames = list(csv.DictReader(fh, delimiter=";"))
    n = len(frames)
    presencia = {e: np.zeros((ny, nx)) for e in EQUIPOS}
    por_frame = Counter()
    for v in jugadores.values():
        for _, e, _, m in v:
            if e in presencia:
                por_frame[e] += 1
                if m and 0 <= m[0] <= L and 0 <= m[1] <= A:
                    presencia[e][min(ny - 1, int(m[1] / A * ny)), min(nx - 1, int(m[0] / L * nx))] += 1
    # Jugadores de media en cada zona mientras la cámara la ve; donde casi no mira, no se sabe
    with np.errstate(divide="ignore", invalid="ignore"):
        calor = {e: np.where(vis >= 0.08, p / (vis * n), np.nan) for e, p in presencia.items()}

    tercio = {e: np.zeros(3) for e in EQUIPOS}
    for f, (_, e, _, m) in poseedor.items():
        if e in tercio and m:
            tercio[e][min(2, max(0, int(m[0] / L * 3)))] += paso / fps
    tramos = []
    for a, b in zip(ctrl, ctrl[1:] + [None]):
        fin = b.f0 if b and (b.f0 - a.f1) / fps <= 4 else a.f1 + 1
        if a.equipo not in EQUIPOS:
            continue
        if tramos and tramos[-1][0] == a.equipo and a.f0 / fps - tramos[-1][2] < 0.05:
            tramos[-1][2] = fin / fps
        else:
            tramos.append([a.equipo, a.f0 / fps, fin / fps])
    total = sum(pos[e] for e in EQUIPOS)
    cuenta = {e: Counter() for e in EQUIPOS}
    metros = defaultdict(list)
    for e in evs:
        if e["tipo"] == "pase":
            cuenta[e["equipo_de"]]["pases"] += 1
            if e["distancia_m"] is not None:
                metros[e["equipo_de"]].append(e["distancia_m"])
        else:
            cuenta[e["equipo_de"]]["perdidas"] += 1
            cuenta[e["equipo_a"]]["recuperaciones"] += 1
    return dict(meta=meta, L=L, A=A, evs=evs, tramos=tramos, calor=calor, tercio=tercio, cuenta=cuenta, metros=metros,
                pos_s={e: pos[e] for e in EQUIPOS}, pct={e: 100 * pos[e] / total if total else 0 for e in EQUIPOS},
                larga={e: max((b - a for q, a, b in tramos if q == e), default=0) for e in EQUIPOS},
                t0=meta["inicio_s"], t1=meta["fin_s"],
                calidad=dict(calibrado=sum(f["homografía"] in ("anclado", "seguimiento") for f in frames) / max(1, n),
                             balon=sum(int(f["frame"]) in balon for f in frames) / max(1, n),
                             asignado=sum(int(f["frame"]) in poseedor for f in frames) / max(1, n),
                             visibles={e: por_frame[e] / max(1, n) for e in EQUIPOS}))


# ------------------------------------------------------------------ textos
def reloj(s):
    s = int(round(s))
    return f"{s // 60}:{s % 60:02d}"


def es(x, nd=0):
    return f"{x:.{nd}f}".replace(".", ",")


def lista(xs):
    return xs[0] if len(xs) == 1 else ", ".join(xs[:-1]) + " y " + xs[-1]


POCO_S = 60  # con menos posesión conocida que esto no se dice quién tuvo más el balón


def titular(d, nom):
    a, b = sorted(EQUIPOS, key=lambda e: -d["pct"][e])
    if not sum(d["pos_s"].values()):
        return "No se pudo medir la posesión en este tramo"
    if sum(d["pos_s"].values()) < POCO_S:
        n = len(d["evs"])
        return f"{n} acciones vistas con claridad" if n > 1 else "Muy pocos datos del balón en este tramo"
    medido = sum(d["pos_s"].values())
    # Unos segundos sueltos de un partido largo no son "el partido": se dice en el propio titular
    parcial = " en lo que se pudo medir" if medido < max(120, 0.2 * (d["t1"] - d["t0"])) else ""
    ra, rb = d["cuenta"][a]["recuperaciones"], d["cuenta"][b]["recuperaciones"]
    # Con pocos robos, una diferencia pequeña es azar: no se lleva al titular
    robo = "" if abs(ra - rb) <= 2 * (ra + rb) ** 0.5 else nom[a if ra > rb else b]
    if d["pct"][a] < 55:
        return "Balón repartido" + parcial + (f", pero {robo} robó más" if robo else "")
    frase = f"{nom[a]} tuvo más el balón"
    if robo:
        return f"{frase} y también robó más" if ra > rb else f"{frase}; {robo} robó más"
    return frase + parcial


# ------------------------------------------------------------------ dibujo (SVG)
def campo_svg(L, A, dentro, titulo, m=2):
    """Campo visto desde arriba, en metros. `dentro` se dibuja encima del césped y debajo de las líneas."""
    fondo, encima = dentro
    ay, gy, py = A / 2 - 20.16, A / 2 - 9.16, A / 2
    area = "".join(f'<rect x="{x}" y="{ay}" width="16.5" height="40.32"/><rect x="{x2}" y="{gy}" width="5.5" height="18.32"/>'
                   f'<rect x="{x3}" y="{py - 3.66}" width="1.6" height="7.32"/>'
                   for x, x2, x3 in ((0, 0, -1.6), (L - 16.5, L - 5.5, L)))
    dy = (9.15 ** 2 - 5.5 ** 2) ** 0.5
    arcos = (f'<path d="M16.5 {py - dy}A9.15 9.15 0 0 1 16.5 {py + dy}"/>'
             f'<path d="M{L - 16.5} {py - dy}A9.15 9.15 0 0 0 {L - 16.5} {py + dy}"/>')
    return (f'<svg class="campo" viewBox="{-m} {-m} {L + 2 * m} {A + 2 * m}" role="img" aria-label="{escape(titulo)}">'
            f'<rect class="cesped" width="{L}" height="{A}"/>{fondo}<g class="lineas"><rect width="{L}" height="{A}"/>'
            f'<path d="M{L / 2} 0V{A}"/><circle cx="{L / 2}" cy="{py}" r="9.15"/>{area}{arcos}</g>{encima}</svg>')


def mapa_eventos(d, nom):
    out = []
    for i, e in enumerate(d["evs"]):
        if not (e["origen"] and e["destino"]):
            continue
        (x0, y0), (x1, y1) = e["origen"], e["destino"]
        k = EQUIPOS.index(e["equipo_de"])
        t = reloj(e["f0"] / d["meta"]["fps"])
        if e["tipo"] in ("tiro", "gol"):
            tip = f"{t} · {e['tipo'].capitalize()} de {nom[e['equipo_de']]}"
            forma = f'<circle class="{e["tipo"]} aro2" cx="{x0:.1f}" cy="{y0:.1f}" r="1.7"/><circle class="toque" cx="{x0:.1f}" cy="{y0:.1f}" r="3"/>'
        elif e["tipo"] == "pase":
            tip = f"{t} · Pase de {nom[e['equipo_de']]}, {es(e['distancia_m'])} m"
            v = np.array([x1 - x0, y1 - y0])
            u = v / max(1e-6, np.hypot(*v))
            p, q = np.array([x1, y1]) - 2.2 * u, np.array([-u[1], u[0]]) * 1.1
            forma = (f'<path class="pase" d="M{x0:.1f} {y0:.1f}L{p[0]:.1f} {p[1]:.1f}"/><circle class="aro" cx="{x0:.1f}" cy="{y0:.1f}" r="1"/>'
                     f'<path class="punta" d="M{x1:.1f} {y1:.1f}L{(p + q)[0]:.1f} {(p + q)[1]:.1f}L{(p - q)[0]:.1f} {(p - q)[1]:.1f}Z"/>'
                     f'<path class="toque" d="M{x0:.1f} {y0:.1f}L{x1:.1f} {y1:.1f}"/>')
        else:
            k = 1 - k  # se pinta del equipo que recupera, donde recupera
            tip = f"{t} · Recuperación de {nom[EQUIPOS[k]]}"
            forma = (f'<rect class="robo aro" x="{x1 - 1.35:.1f}" y="{y1 - 1.35:.1f}" width="2.7" height="2.7" transform="rotate(45 {x1:.1f} {y1:.1f})"/>'
                     f'<circle class="toque" cx="{x1:.1f}" cy="{y1:.1f}" r="3"/>')
        out.append(f'<g class="e{k}" tabindex="0" data-tip="{escape(tip)}">{forma}</g>')
    return campo_svg(d["L"], d["A"], ("", "".join(out)), "Pases y recuperaciones sobre el campo")


def mapa_calor(d, e, nombre, maximo):
    ny, nx = d["calor"][e].shape
    cw, ch, g = d["L"] / nx, d["A"] / ny, 0.12
    k, celdas = EQUIPOS.index(e), []
    for r in range(ny):
        for c in range(nx):
            v = d["calor"][e][r, c]
            caja = f'x="{c * cw + g:.2f}" y="{r * ch + g:.2f}" width="{cw - 2 * g:.2f}" height="{ch - 2 * g:.2f}"'
            if np.isnan(v):
                celdas.append(f'<rect class="nv" {caja}/>')
            elif v > 0:
                celdas.append(f'<rect class="c{k}" {caja} fill-opacity="{min(1, v / maximo) ** 0.8:.2f}" '
                              f'data-tip="{escape(nombre)}: {es(v, 2)} jugadores de media en esta zona"/>')
    return campo_svg(d["L"], d["A"], ("".join(celdas), ""), f"Zonas ocupadas por {nombre}")


def linea_tiempo(d, nom):
    """Dos carriles, uno por equipo: cuándo tuvo el balón y dónde hubo recuperaciones."""
    t0, t1 = d["t0"], d["t1"]
    X = lambda t: 100 * (t - t0) / (t1 - t0)
    paso = next(p for p in (5, 10, 30, 60, 120, 300, 600, 900) if (t1 - t0) / p <= 8)
    marcas = np.arange(np.ceil(t0 / paso) * paso, t1 + 0.1, paso)
    carriles = ""
    for k, e in enumerate(EQUIPOS):
        bloques = "".join(f'<i class="f{k}" style="left:{X(a):.2f}%;width:{max(0.25, X(b) - X(a)):.2f}%" tabindex="0" '
                          f'data-tip="{escape(nom[e])} con el balón · {reloj(a)} a {reloj(b)} ({es(b - a, 1)} s)"></i>'
                          for q, a, b in d["tramos"] if q == e)
        robos = "".join(f'<b class="f{k}" style="left:{X(v["f1"] / d["meta"]["fps"]):.2f}%" data-tip="Recuperación de {escape(nom[e])} · {reloj(v["f1"] / d["meta"]["fps"])}"></b>'
                        for v in d["evs"] if v["tipo"] == "pérdida" and v["equipo_a"] == e)
        carriles += f'<div class="carril"><span>{escape(nom[e])}</span><div>{bloques}{robos}</div></div>'
    eje = "".join(f'<span style="left:{X(m):.2f}%">{reloj(m)}</span>' for m in marcas if 1 < X(m) < 97)
    return f'<div class="tiempo">{carriles}<div class="carril eje"><span></span><div>{eje}</div></div></div>'


def barras_zonas(d, nom, ataca0):
    filas = ""
    for k, e in enumerate(EQUIPOS):
        v = d["tercio"][e]
        if ataca0:  # ordenadas de la defensa propia al ataque
            v = v if (ataca0 == "der") == (k == 0) else v[::-1]
        tot = v.sum()
        if not tot:
            filas += f'<div class="fila"><span>{escape(nom[e])}</span><p>Sin datos suficientes</p></div>'
            continue
        zonas = ("defensa", "medio", "ataque") if ataca0 else ("izquierda", "centro", "derecha")
        filas += f'<div class="fila"><span>{escape(nom[e])}</span>' + "".join(
            f'<div class="z" tabindex="0" data-tip="{escape(nom[e])}, {z}: {es(100 * x / tot)} % ({es(x, 1)} s)">'
            f'<strong>{es(100 * x / tot)} %</strong><div><i class="f{k}" style="width:{100 * x / tot:.0f}%"></i></div></div>'
            for x, z in zip(v, zonas)) + "</div>"
    return filas


def comparativa(d, nom):
    """Cifras enfrentadas: una barra hacia cada lado desde el centro."""
    c = d["cuenta"]
    filas = [("Tiempo con el balón", [d["pos_s"][e] for e in EQUIPOS], lambda v: f"{es(v)} s"),
             ("Posesión más larga", [d["larga"][e] for e in EQUIPOS], lambda v: f"{es(v, 1)} s"),
             ("Pases" if d.get("revision") else "Pases detectados", [c[e]["pases"] for e in EQUIPOS], es),
             ("Longitud media de pase", [float(np.mean(d["metros"][e])) if d["metros"][e] else None for e in EQUIPOS], lambda v: f"{es(v, 1)} m"),
             ("Recuperaciones" if d.get("revision") else "Recuperaciones detectadas", [c[e]["recuperaciones"] for e in EQUIPOS], es)]
    if any(c[e]["tiros"] for e in EQUIPOS):  # solo existen si alguien los añade a mano: el programa no los detecta
        filas.insert(2, ("Tiros (con los goles)", [c[e]["tiros"] for e in EQUIPOS], es))
    out = ""
    for nombre, (a, b), f in filas:
        m = max(a or 0, b or 0) or 1
        lado = lambda k, v: (f'<strong>{f(v) if v is not None else "–"}</strong><div class="b{k}"><i class="f{k}" style="width:{100 * (v or 0) / m:.0f}%"></i></div>')
        out += f'<div class="duelo"><div class="izq">{lado(0, a)}</div><span>{nombre}</span><div class="der">{lado(1, b)}</div></div>'
    return out


# ------------------------------------------------------------------ página
CSS = """
:root{color-scheme:light;--bg:#fff;--ink:#15191c;--sub:#5a6268;--line:#dfe3e6;--campo:#f1f3f2;--raya:#a9b2ae;--t0:VAR0;--t1:VAR1}
@media(prefers-color-scheme:dark){:root{color-scheme:dark;--bg:#14181a;--ink:#eef1f2;--sub:#a4adb2;--line:#2e3539;--campo:#1d2326;--raya:#59646a;--t0:VAR2;--t1:VAR3}}
*{box-sizing:border-box;min-width:0}
body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.5 Bahnschrift,"DIN Alternate","Segoe UI",system-ui,sans-serif;overflow-x:clip}
.p{padding:0 max(5vw,16px);max-width:calc(1160px + 10vw);margin:auto}
header.p{padding-block:clamp(20px,3vw,40px) 20px}
h1{font-size:clamp(32px,5vw,56px);line-height:1.04;margin:0 0 12px;font-weight:700;text-wrap:balance;max-width:20ch}
h2{font-size:clamp(22px,2.4vw,28px);line-height:1.15;margin:0 0 6px;font-weight:700}
p{margin:0;max-width:68ch;color:var(--sub)}
.pos{display:flex;color:#fff;margin-top:8px;print-color-adjust:exact;-webkit-print-color-adjust:exact}
.pos div{padding:clamp(18px,3vw,40px) max(5vw,16px);display:flex;flex-direction:column;overflow:visible;white-space:nowrap}
.pos div:last-child{text-align:right;align-items:flex-end;border-left:2px solid var(--bg)}
.pos b{font-size:clamp(48px,11vw,136px);line-height:.9;font-weight:700}.pos b small{font-size:.45em}
.pos span{font-size:clamp(16px,2vw,24px)}
.f0{background:#C0}.f1{background:#C1}
i.f0,b.f0{background:var(--t0)}i.f1,b.f1{background:var(--t1)}
section{padding-block:clamp(28px,4vw,56px) 0}
.dos{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:clamp(20px,3vw,40px);margin-top:18px}
.juego{display:grid;grid-template-columns:minmax(0,1.7fr) minmax(0,1fr);gap:clamp(20px,3vw,48px);align-items:center}
.duelo{display:grid;grid-template-columns:minmax(0,1fr) 9.5em minmax(0,1fr);gap:16px;align-items:center;padding:12px 0;border-top:1px solid var(--line)}
.duelo>span{text-align:center;color:var(--sub);font-size:15px;line-height:1.2}
.duelo>div{display:flex;align-items:center;gap:14px}.duelo .izq{flex-direction:row}.duelo .der{flex-direction:row-reverse}
.duelo strong{font-size:clamp(20px,2.6vw,30px);line-height:1;white-space:nowrap;min-width:4.2em}.duelo .der strong{text-align:right}
.duelo>div>div{flex:1;display:flex;height:12px}.b0{justify-content:flex-end}
.duelo i{height:12px;display:block}.b0 i{border-radius:4px 0 0 4px}.b1 i{border-radius:0 4px 4px 0}
.campo{width:100%;height:auto;display:block;print-color-adjust:exact;-webkit-print-color-adjust:exact}
.cesped{fill:var(--campo)}.lineas{fill:none;stroke:var(--raya);stroke-width:.25;pointer-events:none}
.e0{color:var(--t0)}.e1{color:var(--t1)}.pase{fill:none;stroke:currentColor;stroke-width:.55;stroke-linecap:round}
.punta,.robo,circle.aro{fill:currentColor}.aro{stroke:var(--campo);stroke-width:.35}.toque{stroke:transparent;stroke-width:4;fill:transparent}
.campo g[tabindex]:hover .pase,.campo g[tabindex]:focus .pase{stroke-width:.9}.campo g:focus{outline:none}
.tiro{fill:var(--campo);stroke:currentColor;stroke-width:.6}.gol{fill:currentColor;stroke:var(--ink);stroke-width:.6}
.c0{fill:var(--t0)}.c1{fill:var(--t1)}.nv{fill:var(--bg)}
.ley{display:flex;flex-wrap:wrap;gap:6px 20px;margin-top:12px;font-size:14px;color:var(--sub)}.ley span{display:flex;align-items:center;gap:7px}
.ley svg{width:22px;height:12px;flex:none}.ley em{width:14px;height:14px;border:1px solid var(--line);display:block}
.esc{width:110px;height:10px;border-radius:2px}
figure{margin:0}figcaption{font-size:18px;font-weight:700;margin-bottom:8px;display:flex;align-items:center;gap:9px}
figcaption i{width:12px;height:12px;border-radius:50%}
.tiempo{margin-top:20px}.carril{display:grid;grid-template-columns:8.5em minmax(0,1fr);align-items:center;margin-bottom:8px}
.carril>span{font-size:15px;padding-right:10px;overflow-wrap:anywhere}.carril>div{position:relative;height:34px;background:var(--campo)}
.carril i{position:absolute;top:8px;height:18px;border-radius:3px}.carril b{position:absolute;top:-3px;width:9px;height:9px;transform:translateX(-50%) rotate(45deg);outline:2px solid var(--bg)}
.eje>div{height:20px;background:none}.eje div span{position:absolute;transform:translateX(-50%);font-size:13px;color:var(--sub);font-variant-numeric:tabular-nums}
.fila{display:grid;grid-template-columns:8.5em repeat(3,minmax(0,1fr));gap:0 20px;align-items:center;margin-top:16px}
.fila>p{grid-column:2/5}.z strong{font-size:22px;line-height:1.2}.z div{background:var(--campo);height:12px;border-radius:0 4px 4px 0}.z i{display:block;height:12px;border-radius:0 4px 4px 0}
.cab{font-size:15px;color:var(--sub);border-bottom:1px solid var(--line);padding-bottom:6px}
.fia{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:24px;margin:18px 0}.fia strong{display:block;font-size:34px;line-height:1.1}.fia span{color:var(--sub);font-size:15px;line-height:1.3;display:block}
ul{margin:8px 0 0;padding-left:1.1em;color:var(--sub);max-width:72ch}li{margin-bottom:5px}
details{margin-top:18px}summary{cursor:pointer;padding:10px 0;font-weight:700}
.tw{overflow-x:auto}table{border-collapse:collapse;width:100%;font-size:15px}th,td{text-align:left;padding:7px 14px 7px 0;border-bottom:1px solid var(--line)}td:first-child,td:last-child{font-variant-numeric:tabular-nums}
footer{padding-block:36px;font-size:14px;color:var(--sub)}
#tip{position:fixed;pointer-events:none;background:var(--ink);color:var(--bg);padding:6px 10px;border-radius:4px;font-size:14px;max-width:260px;opacity:0;z-index:9}
:focus-visible{outline:2px solid var(--ink);outline-offset:2px}
@media screen and (max-width:760px){.juego,.dos{grid-template-columns:minmax(0,1fr)}.fia{grid-template-columns:repeat(2,minmax(0,1fr))}.carril{grid-template-columns:minmax(0,1fr);gap:4px}.eje>span{display:none}.fila{grid-template-columns:repeat(3,minmax(0,1fr));gap:4px 12px}.fila>span:first-child{grid-column:1/4}.fila>p{grid-column:1/4}.cab>span:first-child{display:none}
.duelo{grid-template-columns:repeat(2,minmax(0,1fr));gap:4px 12px}.duelo>span{grid-column:1/3;grid-row:1;text-align:left}.duelo>div{flex-direction:column!important;align-items:stretch;gap:6px}.duelo>div>div{flex:none}}
@media print{@page{size:A4;margin:12mm 10mm}:root{color-scheme:light;--bg:#fff;--ink:#15191c;--sub:#5a6268;--line:#dfe3e6;--campo:#f1f3f2;--raya:#a9b2ae;--t0:VAR0;--t1:VAR1}
*{print-color-adjust:exact;-webkit-print-color-adjust:exact}body{font-size:12px}.p{padding:0}.pos div{padding:16px}.pos b{font-size:72px}section{padding-top:22px;break-inside:avoid}h1{font-size:34px}h2{font-size:18px}#tip,.pantalla{display:none}
section{padding-bottom:0}.duelo{padding:7px 0}.duelo strong{font-size:18px}.fia strong{font-size:24px}.fia span,.duelo>span,.fila,.carril>span,.ley,table{font-size:11px}figcaption{font-size:13px}footer{padding-block:14px;font-size:11px}th,td{padding-block:4px}
.tabla{break-inside:auto}tr{break-inside:avoid}}
"""

JS = """{const t=document.getElementById('tip');const ver=(e,x,y)=>{const n=e.target.closest&&e.target.closest('[data-tip]');if(!n){t.style.opacity=0;return}
t.textContent=n.dataset.tip;t.style.opacity=1;const r=t.getBoundingClientRect();t.style.left=Math.max(8,Math.min(innerWidth-r.width-8,x-r.width/2))+'px';t.style.top=(y-r.height-14<4?y+18:y-r.height-14)+'px'};
document.addEventListener('pointermove',e=>ver(e,e.clientX,e.clientY));document.addEventListener('focusin',e=>{const b=e.target.getBoundingClientRect();ver(e,b.left+b.width/2,b.top)});
document.addEventListener('focusout',()=>t.style.opacity=0);
addEventListener('beforeprint',()=>document.querySelectorAll('details').forEach(d=>d.open=true))}"""


def pagina(d, nom, tonos, titulo, marcador=None, ataca0=None):
    a, b = EQUIPOS
    n_ev = len(d["evs"])
    con_sitio = sum(bool(e["origen"] and e["destino"]) for e in d["evs"])
    rev = d.get("revision")
    aviso = "Pases y recuperaciones son solo los que se vieron con claridad: en el partido hubo bastantes más."
    if rev:
        aviso = (f"Jugadas revisadas a mano con el vídeo: {rev['revisadas']} de las {rev['auto']} que detectó el programa"
                 + (f", y {rev['nuevas']} añadidas" if rev["nuevas"] else "") + ". Puede que falten otras.")
    accion = {"pase": "Pase", "pérdida": "Recuperación", "tiro": "Tiro", "gol": "Gol"}
    ley_tiros = "".join(f'<span><svg viewBox="0 0 22 12"><circle class="{t}" style="stroke-width:2" cx="11" cy="6" r="4.5"/></svg>{accion[t]}</span>'
                        for t in ("tiro", "gol") if any(e["tipo"] == t for e in d["evs"]))
    maximo = max(0.05, float(np.nanpercentile(np.concatenate([d["calor"][e][np.isfinite(d["calor"][e])] for e in EQUIPOS]), 98)))
    q = d["calidad"]
    css = CSS
    for i, v in enumerate((tonos[0][0], tonos[1][0], tonos[0][1], tonos[1][1])):
        css = css.replace(f"VAR{i}", v)
    css = css.replace("#C0", tonos[0][0]).replace("#C1", tonos[1][0])
    minutos = (d["t1"] - d["t0"]) / 60
    medido = sum(d["pos_s"].values())
    resumen = (f"{es(minutos, 0) + ' minutos' if minutos >= 2 else es(60 * minutos) + ' segundos'} analizados, del {reloj(d['t0'])} al {reloj(d['t1'])} del vídeo. "
               f"La posesión se reparte sobre los {reloj(medido)} min en los que se sabe quién tenía el balón"
               + (": es muy poco para decir quién dominó." if medido < POCO_S else "."))
    pct_a = round(d["pct"][a])
    banda = (f'<div class="pos" role="img" aria-label="Posesión: {escape(nom[a])} {pct_a} %, {escape(nom[b])} {100 - pct_a} %">'
             f'<div class="f0" style="width:{pct_a}%"><b>{pct_a}<small> %</small></b><span>{escape(nom[a])}</span></div>'
             f'<div class="f1" style="width:{100 - pct_a}%"><b>{100 - pct_a}<small> %</small></b><span>{escape(nom[b])}</span></div></div>') if medido else ""
    filas = "".join(f"<tr><td>{reloj(e['f0'] / d['meta']['fps'])}</td><td>{accion[e['tipo']]}</td>"
                    f"<td>{escape(nom[e['equipo_a'] if e['tipo'] == 'pérdida' else e['equipo_de']])}</td>"
                    f"<td>{es(e['distancia_m'], 1) + ' m' if e['distancia_m'] is not None else '–'}</td></tr>" for e in d["evs"])
    ley_eq = "".join(f'<span><svg viewBox="0 0 22 12"><circle cx="11" cy="6" r="5" class="c{k}"/></svg>{escape(nom[e])}</span>' for k, e in enumerate(EQUIPOS))
    figs = "".join(f'<figure><figcaption><i class="f{k}"></i>{escape(nom[e])}</figcaption>{mapa_calor(d, e, nom[e], maximo)}'
                   f'<div class="ley"><span><div class="esc" style="background:linear-gradient(90deg,var(--campo),var(--t{k}))"></div>0 a {es(maximo, 1)} jugadores</span>'
                   f'<span><em></em>La cámara apenas lo ve</span></div></figure>' for k, e in enumerate(EQUIPOS))
    vis = q["visibles"]
    zonas = ("Defensa", "Medio", "Ataque") if ataca0 else ("Tercio izquierdo", "Tercio central", "Tercio derecho")
    return f"""<!DOCTYPE html>
<html lang="es"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{escape(titulo)}</title><style>{css}</style></head><body>
<header class="p"><h1>{escape(titular(d, nom))}</h1><p>{escape(titulo)}{f" · Marcador {escape(marcador)}" if marcador else ""}. {resumen}</p></header>
{banda if medido >= POCO_S else ""}
<main class="p">
<section><h2>Cara a cara</h2><p>{aviso}</p>{comparativa(d, nom)}</section>
<section><h2>Quién tuvo el balón, minuto a minuto</h2><p>Cada bloque es una posesión y cada rombo, una recuperación. En los huecos no se sabe quién lo tenía o el juego estaba parado.</p>{linea_tiempo(d, nom)}</section>
<section><div class="juego"><div>{mapa_eventos(d, nom)}</div><div><h2>{"Las jugadas" if ley_tiros else "Pases y recuperaciones"}</h2>
<p>{n_ev} {"acción" if n_ev == 1 else "acciones"}{"" if con_sitio == n_ev else f", {con_sitio} con su sitio en el campo"}. El minuto de cada una está en la tabla del final<span class="pantalla"> y al pasar el cursor por encima</span>.</p>
<div class="ley">{ley_eq}<span><svg viewBox="0 0 22 12"><path d="M2 6H15" stroke="currentColor" stroke-width="2"/><path d="M21 6L14 2.5V9.5Z" fill="currentColor"/></svg>Pase completado</span>
<span><svg viewBox="0 0 22 12"><rect x="7" y="2" width="8" height="8" transform="rotate(45 11 6)" fill="currentColor"/></svg>Recuperación</span>{ley_tiros}</div></div></div></section>
<section><h2>Dónde tuvo el balón cada equipo</h2><p>Reparto del tiempo con el balón en los pies, por tercios del campo.</p>
<div class="fila cab"><span></span>{"".join(f"<span>{z}</span>" for z in zonas)}</div>{barras_zonas(d, nom, ataca0)}</section>
<section><h2>Qué zonas ocupó cada equipo</h2><p>Jugadores que hay de media en cada zona mientras la cámara la enfoca. Ya descuenta que la cámara no mira a todas partes por igual.</p><div class="dos">{figs}</div></section>
<section><h2>Hasta dónde fiarse de estos datos</h2>
<div class="fia"><div><strong>{es(100 * q['calibrado'])} %</strong><span>del tiempo con la posición en el campo calculada</span></div>
<div><strong>{es(100 * q['balon'])} %</strong><span>del tiempo con el balón localizado</span></div>
<div><strong>{es(100 * q['asignado'])} %</strong><span>del tiempo con un jugador claro con el balón en los pies</span></div>
<div><strong>{es(vis[a], 1)} y {es(vis[b], 1)}</strong><span>jugadores de {escape(nom[a])} y {escape(nom[b])} a la vista de media</span></div></div>
<ul><li>No es un recuento completo: faltan la mayoría de los pases, sobre todo los rápidos, los aéreos y los que ocurren fuera de plano.</li>
<li>Las posiciones pueden desviarse 2 o 3 metros, más en la banda lejana.</li>
<li>No se dan distancias ni velocidades: el error de posición las infla demasiado.</li>
<li>No hay datos por jugador: el sistema todavía no reconoce a la misma persona durante todo el partido. Los porteros pueden no contar para su equipo.</li></ul></section>
<section class="tabla"><details><summary>Todas las acciones en tabla</summary><div class="tw"><table><thead><tr><th>Vídeo</th><th>Acción</th><th>Equipo</th><th>Distancia</th></tr></thead><tbody>{filas}</tbody></table></div></details></section>
</main><footer class="p">Generado automáticamente a partir del vídeo del partido. No contiene imágenes de personas.</footer>
<div id="tip" role="status"></div><script>{JS}</script></body></html>"""


def a_pdf(html: Path):
    """Imprime el HTML a PDF con Edge o Chrome, si están instalados."""
    rutas = [shutil.which(x) for x in ("msedge", "chrome", "google-chrome", "chromium")]
    rutas += [r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe", r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
              r"C:\Program Files\Google\Chrome\Application\chrome.exe"]
    nav = next((r for r in rutas if r and Path(r).exists()), None)
    if not nav:
        print("No se encontró Edge ni Chrome: abre el HTML y usa Imprimir > Guardar como PDF")
        return
    pdf = html.with_suffix(".pdf")
    pdf.unlink(missing_ok=True)
    subprocess.run([nav, "--headless", "--disable-gpu", "--no-pdf-header-footer", f"--print-to-pdf={pdf}", html.as_uri()],
                   check=True, capture_output=True, timeout=90)
    # Edge puede devolver el control antes de escribir el archivo: se espera a que esté completo
    antes = -1
    for _ in range(60):
        ahora = pdf.stat().st_size if pdf.exists() else -1
        if ahora > 0 and ahora == antes:
            print(f"PDF: {pdf}")
            return
        antes = ahora
        time.sleep(0.5)
    print("El navegador no generó el PDF: abre el HTML y usa Imprimir > Guardar como PDF")


def main(a):
    d = calcular(a.nombre, a.csv_dir)
    tono = [nombre_tono(d["meta"]["colores"][e]) for e in EQUIPOS]
    if tono[0] == tono[1]:  # colores casi iguales: se separan para poder distinguirlos
        tono[1] = "azul" if tono[0] != "azul" else "naranja"
    nom = {e: n or f"Equipo {t}" for e, n, t in zip(EQUIPOS, (a.equipo0, a.equipo1), tono)}
    INFORMES.mkdir(parents=True, exist_ok=True)
    out = Path(a.salida) if a.salida else INFORMES / f"{a.nombre}.html"
    titulo = a.titulo or f"{nom[EQUIPOS[0]]} – {nom[EQUIPOS[1]]}"
    out.write_text(pagina(d, nom, [TONOS[t] for t in tono], titulo, a.marcador, a.ataca0), encoding="utf-8")
    print(f"Informe: {out}")
    for e in EQUIPOS:
        print(f"  {nom[e]}: posesión {d['pct'][e]:.0f} % ({d['pos_s'][e]:.0f} s) | {dict(d['cuenta'][e])}")
    if a.pdf:
        a_pdf(out.resolve())


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--nombre", required=True, help="Nombre base de los CSV (el de --target en detector.py, sin extensión)")
    ap.add_argument("--csv-dir", default=str(CSV_DIR))
    ap.add_argument("--equipo0", default=None, help="Nombre del equipo 0 (camiseta más rojiza)")
    ap.add_argument("--equipo1", default=None, help="Nombre del equipo 1")
    ap.add_argument("--titulo", default=None)
    ap.add_argument("--marcador", default=None, help='Resultado, p. ej. "2-3"')
    ap.add_argument("--ataca0", choices=["izq", "der"], default=None, help="Hacia qué lado del plano ataca el equipo 0")
    ap.add_argument("--salida", default=None, help="Ruta del HTML (por defecto outputs/informes/<nombre>.html)")
    ap.add_argument("--pdf", action="store_true", help="Guardar también en PDF (usa Edge o Chrome)")
    main(ap.parse_args())
