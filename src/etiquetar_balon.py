"""Marcar el balón en imágenes del partido, para entrenar un detector propio.

    python src/etiquetar_balon.py

Abre una página en el navegador (solo en este ordenador). Se hace clic en el balón y se pasa a la imagen
siguiente; si la propuesta del modelo es buena, basta con pulsar espacio. Cada respuesta se guarda al momento
en data/balon/etiquetas.json, así que se puede parar y seguir otro día.

Espera las imágenes en data/balon/img/<frame>.jpg y, para ver el movimiento, <frame>_b.jpg (un instante
después). Las propuestas, opcionales, van en data/balon/propuestas.json: {frame: [[x1, y1, x2, y2, conf], ...]}.
Si existe data/balon/lote.json (lista de frames) solo se muestran esas imágenes; con --todas, todas.
"""
import argparse
import json
import re
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BALON = ROOT / "data" / "balon"
BLOQUE_S = 300       # el partido se divide en bloques de 5 min...
PRUEBA_S = 60        # ...y el último minuto de cada uno se reserva para evaluar


def es_prueba(frame, fps=60):
    """¿Es una imagen reservada para evaluar? Por minutos enteros, para que no se parezca a las de entrenar."""
    return (frame / fps) % BLOQUE_S >= BLOQUE_S - PRUEBA_S


def leer_json(path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def ordenar(frames, propuestas):
    """Primero las de prueba (imprescindibles), luego las dudosas y al final las que el modelo ya ve claras."""
    def clave(f):
        conf = max((p[4] for p in propuestas.get(f, [])), default=0)
        return (0 if es_prueba(int(f)) else 1 if conf < 0.5 else 2, int(f))
    return sorted(frames, key=clave)


PAGINA = r"""<!DOCTYPE html><html lang="es"><meta charset="utf-8"><title>Marcar el balón</title><style>
*{box-sizing:border-box}body{margin:0;background:#14181a;color:#eef1f2;font:16px/1.4 Bahnschrift,"Segoe UI",sans-serif;height:100vh;display:flex;flex-direction:column;overflow:hidden}
#top{display:flex;gap:20px;align-items:center;padding:10px 16px;flex-wrap:wrap}#top b{font-size:20px}#msg{color:#a4adb2}
#bar{flex:1;min-width:120px;height:8px;background:#2e3539;border-radius:4px}#bar i{display:block;height:8px;background:#4a8df0;border-radius:4px;width:0}
#zona{flex:1;min-height:0;display:flex;justify-content:center;align-items:center;padding:0 16px}#lienzo{cursor:crosshair;max-width:100%;max-height:100%}
#pie{padding:10px 16px;display:flex;gap:10px;flex-wrap:wrap}button{background:#2e3539;color:inherit;border:0;border-radius:4px;padding:10px 14px;font:inherit;cursor:pointer}button:hover{background:#3d464b}button:disabled{opacity:.4;cursor:default}button:focus-visible{outline:2px solid #fff}
kbd{background:#14181a;border-radius:3px;padding:1px 7px;margin-left:8px;font:inherit;color:#a4adb2}#lupa{position:fixed;width:260px;height:260px;border:2px solid #eef1f2;border-radius:50%;pointer-events:none;display:none}
</style><div id="top"><b id="n"></b><div id="bar"><i></i></div><span id="msg"></span></div>
<div id="zona"><canvas id="lienzo" width="1920" height="1080"></canvas></div><canvas id="lupa" width="260" height="260"></canvas>
<div id="pie"><button id="ok">Aceptar la propuesta<kbd>Espacio</kbd></button><button id="no">No se ve el balón<kbd>N</kbd></button><button id="duda">No estoy seguro, saltar<kbd>S</kbd></button><button id="mov">Ver el instante siguiente<kbd>B</kbd></button><button id="atras">Volver a la anterior<kbd>←</kbd></button></div>
<script>
const $=i=>document.getElementById(i),c=$('lienzo'),g=c.getContext('2d'),L=$('lupa'),lg=L.getContext('2d');let D,k=0,A=new Image,B=new Image,sig=false,ult=null;
const carga=(im,u)=>new Promise(r=>{im.onload=()=>r(true);im.onerror=()=>r(false);im.src=u});
function pinta(){const d=D[k];if(!d)return;g.drawImage(sig&&B.naturalWidth?B:A,0,0,1920,1080);if(sig)return;
 const caja=(b,col)=>{const x=(b[0]+b[2])/2,y=(b[1]+b[3])/2;g.strokeStyle=col;g.lineWidth=3;g.beginPath();g.arc(x,y,Math.max(16,b[2]-b[0]+6),0,7);g.stroke()};
 if(Array.isArray(d.etiqueta))caja(d.etiqueta,'#4a8df0');else if(d.propuestas[0])caja(d.propuestas[0],'#5fd35f')}
function texto(){const h=D.filter(d=>d.etiqueta!==null).length;$('n').textContent=`${h} de ${D.length}`;document.querySelector('#bar i').style.width=100*h/D.length+'%';const d=D[k];
 $('ok').disabled=!(d&&d.propuestas[0]);$('msg').textContent=!d?'Terminado, ya puedes cerrar esta página':Array.isArray(d.etiqueta)?'Ya marcada (círculo azul). Haz clic para corregirla':d.etiqueta?'Ya respondida: '+(d.etiqueta=='no'?'no se ve':'saltada'):d.propuestas[0]?'¿Es el balón lo del círculo verde? Si no, haz clic en el balón':'Haz clic en el balón'}
async function ir(n){k=Math.max(0,Math.min(D.length,n));sig=false;texto();const d=D[k];if(!d){g.fillStyle='#14181a';g.fillRect(0,0,1920,1080);return}
 const a=new Image,b=new Image;const este=k;await carga(a,`/img/${d.frame}.jpg`);if(este!=k)return;A=a;B=b;pinta();lupa();carga(b,`/img/${d.frame}_b.jpg`);if(D[k+1])new Image().src=`/img/${D[k+1].frame}.jpg`}
let ocupado=false;
async function guarda(v){const d=D[k];if(!d||ocupado)return;ocupado=true;try{const r=await fetch('/guardar',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({frame:d.frame,etiqueta:v})});if(!r.ok)throw 0;d.etiqueta=(await r.json()).etiqueta;await ir(k+1)}catch(e){$('msg').textContent='No se pudo guardar. ¿Sigue abierto el programa?'}finally{ocupado=false}}
const pos=e=>{const r=c.getBoundingClientRect();return[(e.clientX-r.left)*1920/r.width,(e.clientY-r.top)*1080/r.height]};
function lupa(){if(!ult||!D[k]){L.style.display='none';return}const[x,y]=pos(ult);if(x<0||y<0||x>1920||y>1080){L.style.display='none';return}L.style.display='block';
 L.style.left=(ult.clientX+290>innerWidth?ult.clientX-285:ult.clientX+25)+'px';L.style.top=Math.max(4,Math.min(innerHeight-264,ult.clientY-130))+'px';
 lg.fillStyle='#000';lg.fillRect(0,0,260,260);lg.imageSmoothingEnabled=false;lg.drawImage(sig&&B.naturalWidth?B:A,x-26,y-26,52,52,0,0,260,260);lg.strokeStyle='#fffa';lg.beginPath();lg.moveTo(130,0);lg.lineTo(130,105);lg.moveTo(130,155);lg.lineTo(130,260);lg.moveTo(0,130);lg.lineTo(105,130);lg.moveTo(155,130);lg.lineTo(260,130);lg.stroke()}
document.onmousemove=e=>{ult=e;lupa()};c.onclick=e=>{if(sig){sig=false;pinta();lupa();return}guarda(pos(e))};
const mov=()=>{sig=!sig;pinta();lupa();if(sig)$('msg').textContent='Instante siguiente. Pulsa B para volver y marcar';else texto()};
const acep=()=>{const d=D[k];if(d&&d.propuestas[0])guarda(d.propuestas[0].slice(0,4))};
$('ok').onclick=acep;$('no').onclick=()=>guarda('no');$('duda').onclick=()=>guarda('duda');$('mov').onclick=mov;$('atras').onclick=()=>ir(k-1);
document.onkeydown=e=>{const f={' ':acep,n:()=>guarda('no'),s:()=>guarda('duda'),b:mov,arrowleft:()=>ir(k-1)}[e.key.toLowerCase()];if(f&&!e.repeat&&!e.ctrlKey){e.preventDefault();if(document.activeElement)document.activeElement.blur();f()}};
fetch('/lista').then(r=>r.json()).then(d=>{D=d;const p=D.findIndex(x=>x.etiqueta===null);ir(p<0?D.length:p)});
</script></html>"""


def crear_servidor(base: Path, puerto: int = 0, todas: bool = False):
    propuestas = leer_json(base / "propuestas.json")
    etiquetas = leer_json(base / "etiquetas.json")
    lote = None if todas else leer_json(base / "lote.json")
    frames = ordenar([p.stem for p in (base / "img").glob("*.jpg") if p.stem.isdigit() and (not lote or p.stem in lote)], propuestas)
    cerrojo = threading.Lock()

    def lado_balon(y):
        """Tamaño típico del balón a esa altura de la imagen, según las propuestas más seguras."""
        cerca = sorted((abs((b[1] + b[3]) / 2 - y), max(b[2] - b[0], b[3] - b[1])) for ps in propuestas.values() for b in ps if b[4] >= 0.4)[:15]
        return sorted(s for _, s in cerca)[len(cerca) // 2] if cerca else 14

    def normalizar(frame, v):
        """Convierte la respuesta en [x1, y1, x2, y2], "no" o "duda"."""
        if v in ("no", "duda"):
            return v
        v = [float(n) for n in v]
        if len(v) == 4:
            return [round(n, 1) for n in v]
        x, y = v
        for b in propuestas.get(frame, []):  # clic sobre una propuesta: su caja es más precisa
            if b[0] - 3 <= x <= b[2] + 3 and b[1] - 3 <= y <= b[3] + 3 and b[2] - b[0] < 60:
                return [round(n, 1) for n in b[:4]]
        r = lado_balon(y) / 2
        return [round(n, 1) for n in (x - r, y - r, x + r, y + r)]

    class Peticion(BaseHTTPRequestHandler):
        def responder(self, cuerpo, tipo="application/json", codigo=200):
            self.send_response(codigo)
            self.send_header("Content-Type", tipo)
            self.send_header("Content-Length", str(len(cuerpo)))
            self.end_headers()
            self.wfile.write(cuerpo)

        def do_GET(self):
            if self.path == "/":
                return self.responder(PAGINA.encode(), "text/html; charset=utf-8")
            if self.path == "/lista":
                datos = [dict(frame=f, propuestas=propuestas.get(f, []), etiqueta=etiquetas.get(f)) for f in frames]
                return self.responder(json.dumps(datos).encode())
            m = re.fullmatch(r"/img/(\d+(?:_b)?\.jpg)", self.path)
            if m and (base / "img" / m[1]).exists():
                return self.responder((base / "img" / m[1]).read_bytes(), "image/jpeg")
            self.responder(b"{}", codigo=404)

        def do_POST(self):
            # Solo se acepta JSON: otra página web abierta en el navegador no puede enviarlo sin permiso
            if self.path != "/guardar" or self.headers.get("Content-Type") != "application/json":
                return self.responder(b"{}", codigo=404)
            try:
                d = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                if d["frame"] not in frames:
                    raise ValueError("frame desconocido")
                v = normalizar(d["frame"], d["etiqueta"])
            except (KeyError, TypeError, ValueError):
                return self.responder(b"{}", codigo=400)
            with cerrojo:
                etiquetas[d["frame"]] = v
                tmp = base / "etiquetas.tmp"
                tmp.write_text(json.dumps(etiquetas, indent=0), encoding="utf-8")
                tmp.replace(base / "etiquetas.json")
            self.responder(json.dumps(dict(etiqueta=v)).encode())

        def log_message(self, *_):
            pass

    return ThreadingHTTPServer(("127.0.0.1", puerto), Peticion), len(frames)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Marca el balón en imágenes del partido")
    ap.add_argument("--carpeta", type=Path, default=BALON)
    ap.add_argument("--puerto", type=int, default=8765)
    ap.add_argument("--sin-navegador", action="store_true", help="No abrir el navegador")
    ap.add_argument("--todas", action="store_true", help="Mostrar todas las imágenes, no solo las de lote.json")
    a = ap.parse_args()
    servidor, n = crear_servidor(a.carpeta, a.puerto, a.todas)
    if not n:
        raise SystemExit(f"No hay imágenes en {a.carpeta / 'img'}")
    url = f"http://127.0.0.1:{servidor.server_port}/"
    print(f"{n} imágenes. Abre {url} (Ctrl+C para terminar; lo marcado ya está guardado)", flush=True)
    if not a.sin_navegador:
        webbrowser.open(url)
    try:
        servidor.serve_forever()
    except KeyboardInterrupt:
        pass
