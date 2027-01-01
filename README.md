# Computer Vision Fútbol

Detección y tracking de jugadores, asignación de equipos por color de camiseta, posición de cada jugador en metros sobre el campo (homografía) y reconstrucción de la trayectoria del balón en vídeos de fútbol, usando un modelo YOLO preentrenado en COCO. El resultado es un informe del partido por equipos, en HTML o PDF.

## La aplicación

En Windows, haz doble clic en **`Abrir Pizarra.bat`** (necesita Python; la primera vez pregunta si instala lo que falta). En otros sistemas: `python src/app.py`.

1. **Nuevo partido.** Elige el vídeo, escribe los equipos y el color de sus camisetas, y decide si analizar todo o un trozo.
2. **Señala el campo.** Elige un punto en el plano y haz clic en el mismo punto de la imagen. Con 4 o más aparecen las líneas del campo para comprobar que encajan.
3. **Análisis.** Tarda unas 4 veces lo que dura el vídeo en un portátil con gráfica integrada. Muestra el tiempo que queda y, si se corta, sigue por donde iba.
4. **Revisar jugadas.** El programa salta a cada jugada que ha detectado y se confirma, se corrige o se descarta. Las que faltan, y los tiros y goles, que no se detectan solos, se añaden parando el vídeo.
5. **Informe.** Se actualiza con cada corrección y se guarda en PDF.

Todo ocurre en tu ordenador: el vídeo no se copia ni se sube a ningún sitio, y la página solo responde a ese equipo. Los partidos se guardan en `data/partidos/`. Para revisar las jugadas, el navegador tiene que poder reproducir el vídeo (MP4 H.264 o WebM).

El resto de este documento explica cómo funciona por dentro y cómo usar cada paso desde la terminal.

## Estructura

```
Computer_Vision_Futbol/
├── Abrir Pizarra.bat         Abre la aplicación en Windows
├── src/
│   ├── app.py                La aplicación: servidor local que une todos los pasos
│   ├── partidos.py           Guarda los partidos, lanza el análisis y aplica las correcciones
│   ├── web/index.html        Las pantallas de la aplicación
│   ├── detector.py           Programa principal: une los pasos y escribe tablas y vídeo
│   ├── extraccion.py         Lectura del vídeo y detección de personas y balón (lo lento)
│   ├── seguimiento.py        Tracker: posición en el campo + camiseta
│   ├── equipos.py            Equipos por color y filtro de no-jugadores
│   ├── calibrar_campo.py     Calibración manual del campo (píxeles -> metros)
│   ├── campo.py              Modelo del campo, homografía y seguimiento de la cámara
│   ├── ball_trajectory.py    Trayectoria del balón a partir de las candidatas
│   ├── unir_tracks.py        Une los trozos de track del mismo jugador (jugador_id)
│   ├── eventos.py            Posesión, pases y pérdidas
│   ├── informe.py            Informe del partido con gráficos (HTML y PDF)
│   ├── desglose.py           Dónde se jugó, quién empujó y llegadas al área (datos del informe)
│   ├── estadisticas.py       Distancia y velocidades a partir de posiciones en metros
│   ├── etiquetar_balon.py    Página local para marcar el balón en imágenes del partido
│   └── entrenar_balon.py     Afina el detector de balón con esas imágenes y lo compara con COCO
├── tests/                    Pruebas automáticas con datos sintéticos
├── models/                   Pesos YOLO (se descargan solos la primera vez)
├── data/                     Vídeos de entrada y sus calibraciones
├── outputs/
│   ├── informes/             Informes en HTML y PDF
│   ├── crudo/                Detecciones guardadas, para repetir el análisis sin releer el vídeo
│   ├── videos/               Vídeos anotados y de revisión
│   └── csv/                  Tablas de detecciones, tracks, frames, candidatas y trayectorias
└── requirements.txt
```

`data/`, `models/` y `outputs/` son carpetas locales y no se incluyen en el repositorio (ver `.gitignore`): los vídeos y sus resultados pueden mostrar a personas reconocibles.

## Instalación

```powershell
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

## Flujo de trabajo

Todos los comandos se ejecutan desde la raíz del proyecto. Sustituye `data/mi_video.mp4` por tu propio vídeo.

1. **Calibrar el campo (opcional, una vez por vídeo).** Abre una ventana con un frame y un plano del campo:

   ```powershell
   python src/calibrar_campo.py --video data/mi_video.mp4 --segundo 60 --largo 100 --ancho 64
   ```

   - Haz clic en un punto del frame y en el mismo punto del plano (en el plano el clic se ajusta solo a esquinas, áreas, centro, penalti...). Hacen falta 4 parejas o más; mejor si están repartidas y no alineadas.
   - Con 4 parejas aparecen las líneas del campo en magenta sobre el frame: si no encajan con las reales, deshaz (`z`) y corrige.
   - Si la cámara gira mucho, guarda varias vistas (`g`) en distintas zonas del campo; `a`/`d` mueven el vídeo 1 s y `A`/`D` 10 s. `q` guarda y sale.
   - Indica las medidas reales con `--largo` y `--ancho` (por defecto 105 x 68 m). Se guarda en `data/mi_video_calibracion.json`.

2. **Detección y tracking.** Genera el vídeo anotado en `outputs/videos/` y las tablas en `outputs/csv/`:

   ```powershell
   python src/detector.py --source data/mi_video.mp4 --target prueba.mp4 --calibracion data/mi_video_calibracion.json
   ```

   Opciones útiles: `--start-seconds`, `--max-seconds`, `--sin-video` (solo tablas, más rápido), `--csv-dir`, `--model`.

   **Velocidad.** Jugadores y balón se detectan en una sola pasada a 1920 px. Si OpenVINO (`pip install openvino`) reconoce la tarjeta gráfica, la usa (`--dispositivo cpu` para evitarlo); el modelo se exporta una vez a `models/`. Leer, detectar y seguir la cámara van en paralelo. En un portátil con Ryzen 5 5600H y gráfica AMD, un vídeo 4K a 60 fps tarda unos 145 ms por frame analizado (antes, casi 600): unos 4-5 minutos por minuto de partido, a 30 frames por segundo.

   La detección se guarda en `outputs/crudo/` por bloques de un minuto: si se corta, el mismo comando sigue por donde iba (51 minutos en 4K tardan unas 4 horas y media). Al repetir el mismo tramo solo se recalculan seguimiento y equipos (unos 2 minutos para 5 de partido). La primera vez con cada vídeo se recorren además 40 frames repartidos por todo el partido para aprender los colores (unos 2 minutos en 4K), y se guardan junto al vídeo.

   Con calibración: `--lineas-campo` dibuja las líneas proyectadas (para revisar que no se desvían), `--sin-minimapa` quita el minimapa y `--margen-campo` ajusta cuántos metros fuera de las líneas sigue contando alguien como jugador.

3. **Trayectoria del balón.** Lee `<nombre>_ball_candidates.csv` y escribe `<nombre>_ball_trajectory.csv` en la misma carpeta:

   ```powershell
   python src/ball_trajectory.py --candidates outputs/csv/prueba_ball_candidates.csv --calibracion data/mi_video_calibracion.json --video data/mi_video.mp4 --out-video prueba_trayectoria.mp4
   ```

4. **Posesión y pases** (necesita los pasos 2 y 3 con calibración). Escribe `<nombre>_eventos.csv` y `<nombre>_resumen.csv`; con `--video` y `--out-video`, también un vídeo de revisión con el jugador que lleva el balón resaltado y cada evento escrito:

   ```powershell
   python src/eventos.py --detecciones outputs/csv/prueba_detecciones.csv --video data/mi_video.mp4 --out-video prueba_eventos.mp4
   ```

5. **Informe.** Necesita los pasos 2 y 3 con calibración (el 4 no hace falta). Escribe `outputs/informes/<nombre>.html`, que se abre sin conexión, y con `--pdf` también el PDF:

   ```powershell
   python src/informe.py --nombre prueba --equipo0 "Rojos CF" --equipo1 "Azules CF" --marcador "2-1" --pdf
   ```

   El equipo 0 es siempre el de camiseta más rojiza. Con `--ataca0 izq` o `--ataca0 der` los tercios del campo se llaman defensa, medio y ataque.

**Pruebas:** `python -m unittest discover tests` (menos de un segundo, sin vídeo).

## Archivos de salida (`outputs/csv/`)

| Archivo | Contenido |
|---|---|
| `<nombre>_detecciones.csv` | Una fila por jugador y frame: track, equipo, caja y posición del balón. Con calibración, también la posición en metros (`campo_x_m`, `campo_y_m`) |
| `<nombre>_tracks.csv` | Resumen por track: equipo, frames visto, duración. Con calibración, distancia recorrida y velocidad media y máxima |
| `<nombre>_frames.csv` | Resumen por frame: jugadores por equipo y si se detectó el balón. Con calibración, estado de la homografía y personas descartadas por estar fuera del campo |
| `<nombre>_ball_candidates.csv` | Todas las detecciones de balón (entrada de `ball_trajectory.py`). Con calibración, también su posición estabilizada (sin el movimiento de la cámara) |
| `<nombre>_ball_trajectory.csv` | Trayectoria final del balón (detectada o interpolada). Con calibración, también en metros (suponiendo el balón en el suelo) |
| `<nombre>_jugadores.csv` | Resumen por jugador tras unir tracks: tracks que lo forman, tiempo visible, distancia y velocidades |
| `<nombre>_eventos.csv` | Pases y pérdidas: momento, pasador, receptor, equipos, distancia y posiciones en metros |
| `<nombre>_resumen.csv` | Por equipo: % de posesión, pases, pérdidas, recuperaciones. Por jugador: pases dados y recibidos, pérdidas, tiempo con el balón |

Los CSV usan `;` como separador y coma decimal (se abren bien en Excel en español). El número de frame es siempre absoluto dentro del vídeo, aunque se use `--start-seconds`.

## Homografía: cómo funciona y límites

- El campo se modela en metros: `x` de 0 a `largo` (de una portería a otra) e `y` de 0 a `ancho` (de la banda de arriba a la de abajo del plano).
- La posición de un jugador es la de sus pies (centro inferior de la caja). La del balón supone que está en el suelo: si va por el aire, la posición en metros no es fiable.
- La cámara puede girar y hacer zoom: el movimiento se sigue con flujo óptico sobre el césped y el fondo (sin jugadores ni rótulos sobreimpresos), y se re-ancla cada 15 frames a las vistas calibradas. Si la cámara se desplaza de sitio (no solo gira), hay que calibrar de nuevo.
- La columna `homografía` de `_frames.csv` indica `anclado` (coincide con una vista calibrada), `seguimiento` (estimada desde el frame anterior), `perdido` (se reutiliza la última) o `sin_calibrar`.
- Las velocidades se suavizan (~0,5 s) y se ignoran saltos de más de 40 km/h, que son errores de proyección.

## Balón: cómo se elige la trayectoria

1. `detector.py` guarda todas las candidatas a balón con confianza baja (0,05), no solo la mejor de cada frame.
2. Con calibración, cada candidata se guarda también en coordenadas estabilizadas: las de la vista más centrada del vídeo, con el giro y el zoom de la cámara descontados. Los focos del estadio o las picas del campo, que el modelo confunde con el balón, se quedan quietos en esas coordenadas aunque la cámara se mueva.
   Además se marca lo que está quieto en el mundo aunque la cámara gire (se comprueba en los frames vecinos con la homografía) y lo que cae sobre el cuerpo de una persona (caras, guantes, dorsales).
3. `ball_trajectory.py` descarta lo marcado como quieto fuera del campo, da menos peso a lo que está sobre un cuerpo o en el aire, elimina lo que está quieto mucho tiempo en esas coordenadas y, además, las luces lejanas: candidatas casi quietas en la imagen durante ~1 s cuya proyección cae fuera del campo (un balón parado en un saque no se elimina porque cae dentro). Después busca la secuencia de candidatas más coherente con la velocidad máxima del balón (programación dinámica). Los parámetros se ajustan solos a la resolución y los fps del vídeo.

Revisión manual en 40 frames de un tramo de 20 s (uno cada 0,5 s) en vídeo 4K grabado de noche: el balón estaba bien localizado en 14 frames con el método anterior (960 px, sin estabilizar), en 34 con el actual analizando los 60 fps y en 30 analizando 30 fps (la opción por defecto, unas 2 veces más rápida). Es una muestra pequeña revisada a ojo, no una evaluación formal.

En otro tramo, elegido sin haberlo usado para ajustar nada, la trayectoria seguía una farola; con las marcas anteriores sigue el balón en 7 de las 8 posiciones revisadas. Aun así, en ese tramo solo hay posición del balón en un tercio de los frames: es la parte más débil del sistema.

### Afinar el detector con imágenes propias

1. Guarda imágenes del partido (1920x1080) en `data/balon/img/<frame>.jpg` y, si quieres ver el movimiento, `<frame>_b.jpg` con un instante posterior.
2. `python src/etiquetar_balon.py` abre una página local para marcar el balón con un clic. Cada respuesta se guarda al momento en `data/balon/etiquetas.json`. Para marcar solo una tanda nueva, pon sus frames en `data/balon/lote.json` (`["000120", ...]`); con `--todas` se ven todas.
3. `python src/entrenar_balon.py` afina el modelo COCO en la CPU, guarda `models/balon_partido.pt` y lo compara con el original. El último minuto de cada 5 se reserva para esa comparación y no se usa para entrenar.
4. Para usarlo: `python src/detector.py ... --ball-model models/balon_partido.pt` (añade una segunda pasada por frame).

Resultado con 276 imágenes marcadas de un partido, en las 87 reservadas (46 con balón):

| Confianza mínima | COCO: encontrados | COCO: falsos por imagen | Afinado: encontrados | Afinado: falsos por imagen |
|---|---|---|---|---|
| 0,05 | 23 | 2,11 | 27 | 0,78 |
| 0,25 | 16 | 0,52 | 23 | 0,14 |
| 0,5 | 9 | 0,09 | 20 | 0,05 |

- **Trayectoria.** En 48 instantes repartidos por dos tramos y revisados a ojo, los aciertos pasan de 13 a 16 y los falsos (luces, botas, marcas del césped) de 12 a 1. El balón sigue sin localizarse en torno a la mitad del tiempo.
- **Tiempo.** La segunda pasada añade unos 90 ms por frame.
- **Segunda tanda, sin mejora.** Se marcaron 195 imágenes más, tomadas de huecos en los que la trayectoria perdía el balón. Solo se veía en 66: en dos de cada tres está tapado o no se distingue, y ahí ningún detector puede encontrarlo. Al reentrenar con ellas, en las 142 imágenes reservadas (62 con balón) y con un máximo de 0,25 falsos por imagen, el modelo nuevo encuentra 27 y el anterior 30, así que se mantiene el anterior. Detectar sobre la imagen 4K a 2560 o 3840 px tampoco cambia el resultado de forma clara (32 y 31) y es más lento.
- El modelo aprende el balón, la cámara y la luz de ese partido. En otro campo hay que comprobarlo y, probablemente, marcar imágenes nuevas.

## Seguimiento, equipos e identidad

**Tracker propio.** ByteTrack solo mira cuánto se solapan las cajas, y en los barullos saltaba de una persona a otra: del árbitro a un jugador, de un equipo al rival. `seguimiento.py` predice a cada persona en metros sobre el campo (el giro de la cámara no cuenta como movimiento) y nunca continúa un track con alguien de otra camiseta. Si duda, corta.

**Equipos.** K-means sobre el color medio del torso, aprendido de todo el partido y solo con quien está dentro del campo. La luminosidad pesa menos que el tono, para que un dorsal blanco o una sombra no cambien a nadie de equipo. Cada track vota con los frames en que el color es claro y nadie lo tapa.

**No-jugadores.** Queda como `otros` quien toca el borde inferior de la imagen en al menos la mitad de sus apariciones (público en primer plano), quien lleva otro color en al menos el 30 % (árbitro, petos) y quien está de mediana fuera de las líneas (banquillo). La primera regla depende de la cámara: con una cámara baja en la banda, un jugador cercano también podría tocar el borde.

Resultados, revisados a ojo y con muestras pequeñas:
- En el tramo de 20 s usado para ajustar, el 98 % de las apariciones de jugadores tiene el equipo correcto y el 0,5 % cae en un track mezclado. Se siguen 16 jugadores por frame; antes, a 960 px, 13.
- En otro tramo de 20 s que no se usó para ajustar nada, los errores de equipo rondan el 2 % de las apariciones: un jugador rojo, dos petos y un trozo de banquillo tomados por azules.

**Límites.** El portero viste distinto y puede quedar como `otros` o en el equipo de color más parecido. Un jugador conserva su ID unos segundos, no todo el partido: `unir_tracks.py` une trozos cuando no hay duda y añade `jugador_id`, pero para tener datos por jugador hará falta leer dorsales. Las distancias y velocidades de `_tracks.csv` y `_jugadores.csv` están infladas por el error de posición (a gente sentada en el banquillo le salen 30-60 m por minuto), por eso no aparecen en el informe.

## Posesión y pases

1. **Quién tiene el balón.** En cada frame, el jugador con el balón junto a los pies (a menos de media altura de su cuerpo, medido en la imagen) y claramente más cerca que el segundo. Se mide en la imagen y no en metros porque la distancia balón-jugador en metros salía muy ruidosa (mediana de 2,6 m) y se dispara cuando el balón va por el aire. Un balón más alto que las rodillas no cuenta: va en las manos o por el aire. Tampoco cuenta si está muy por debajo de los pies (varios metros por delante) o si un rival tapa al jugador.
2. **Si lo ha tocado.** Pasar cerca no es tocar: un control solo cuenta si la velocidad del balón cambia, medida en metros justo antes y justo después. Si no se puede medir, se exige que lo tenga al menos 0,3 s. Además, el balón debe haberse visto con confianza de 0,5 o más al menos una vez, lo que descarta botas y luces. Ese umbral está pensado para el detector afinado; con el de COCO se pierden más toques.
3. **Qué pasó entre dos controles.** Si el balón pasa a un compañero, es un pase; si pasa a un rival, una pérdida (y una recuperación para el otro equipo). Se descartan:
   - todo lo que ocurre con el juego parado (faltas, goles, saques), que se nota en que la mayoría de los jugadores camina;
   - los pases en los que nunca se vio a la vez a pasador y receptor, separados al menos 3 m;
   - los cambios entre compañeros a menos de 3 m, que suelen ser el mismo jugador con otro ID;
   - los cambios a un rival pegado que conserva el balón menos de 0,5 s y no lo sigue un compañero, que son forcejeos;
   - los cambios que exigirían un balón a más de 30 m/s, si no se le vio todo el rato;
   - los huecos de más de 1 s en los que casi no se ve el balón;
   - las personas cortadas por el borde inferior de la imagen (público en primer plano).
4. **Posesión.** El tiempo desde que un equipo controla el balón hasta que lo controla el otro.

Revisión a ojo de los eventos, siguiendo cada jugada fotograma a fotograma (con el detector de balón afinado):

| Tramo | Eventos | Correctos | ¿Se usó para ajustar las reglas? |
|---|---|---|---|
| 5 minutos | 7 | 7 | Sí |
| 2 minutos (A) | 1 | 0 | Se miró durante el ajuste |
| 2 minutos (B) | 3 | 3 | Sí, tras una primera prueba a ciegas con 1 correcto de 2 |
| 2,5 minutos (C) | 1 | 1 | No |
| 51 minutos: 16 al azar de los 27 fuera de los tramos anteriores | 16 | 11 (4 dudosos, 1 falso) | No |

Con las reglas anteriores, en el tramo de 5 minutos salían 12 eventos y solo unos 5 eran correctos: se contaban como pérdidas los pases que rodaban junto a un rival. La última fila es la más representativa; las demás son muestras muy pequeñas.

**El sistema se deja la mayoría de los pases.** Prefiere callar a inventar: en los 51 minutos localiza el balón el 45 % del tiempo y solo en el 12 % hay un jugador claro con él (42 pases y pérdidas en total). Los pases y robos del informe son ejemplos vistos con claridad, no un recuento, y con tramos cortos la posesión es orientativa.

## Informe: dónde se jugó

El balón solo se localiza parte del tiempo, pero los jugadores se ven casi siempre. `desglose.py` usa la mediana de sus posiciones como zona de juego y de ahí salen el empuje minuto a minuto, los tramos y los tercios. Descarta el juego parado. En el partido de 51 minutos, en los instantes con balón detectado con seguridad, la zona estimada coincide con el tercio del balón el 82 % de las veces (diferencia mediana de 6,7 m).

- **Hacia dónde ataca cada equipo.** Se usa lo indicado en la aplicación o en `--ataca0`. Si falta, se deduce: cada equipo está, de media, más cerca de la portería que defiende. Supone que no cambian de campo dentro del vídeo.
- **Portero con ropa parecida a la del rival.** Quien pasa casi todo su tiempo en la portería que ataca su supuesto equipo es en realidad el portero contrario: se pasa a `otros` para que no cuente.
- **Llegadas al área.** Veces que se vio el balón dentro del área con algún atacante también dentro, sin contar el juego parado. Es un mínimo: faltan las que tuvieron el balón tapado. De las 17 de ese partido se miró una imagen de cada una y en todas el balón estaba en el área; no se ha comprobado cuántas faltan.
- **Pases y robos por dirección y zona.** Salen solo de las jugadas vistas con claridad, que son pocas.

