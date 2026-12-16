# Computer Vision Fútbol

Detección y tracking de jugadores, asignación de equipos por color de camiseta, posición de cada jugador en metros sobre el campo (homografía) y reconstrucción de la trayectoria del balón en vídeos de fútbol, usando un modelo YOLO preentrenado en COCO.

## Estructura

```
Computer_Vision_Futbol/
├── src/
│   ├── detector.py           Detección + tracking de jugadores, equipos y balón
│   ├── calibrar_campo.py     Calibración manual del campo (píxeles -> metros)
│   ├── campo.py              Modelo del campo, homografía y seguimiento de la cámara
│   ├── ball_trajectory.py    Trayectoria del balón a partir de las candidatas
│   ├── unir_tracks.py        Une los trozos de track del mismo jugador (jugador_id)
│   └── estadisticas.py       Distancia y velocidades a partir de posiciones en metros
├── models/                   Pesos YOLO (se descargan solos la primera vez)
├── data/                     Vídeos de entrada y sus calibraciones
├── outputs/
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

   Opciones útiles: `--start-seconds`, `--max-seconds`, `--imgsz`, `--clusters`, `--csv-dir`, `--model`.
   El balón se busca en una pasada aparte a más resolución (`--ball-imgsz`, 1920 por defecto): a 960 px un balón en vídeo 4K ocupa 4-5 píxeles y el modelo no lo ve.

   **Velocidad.** Todo corre en CPU. Por defecto:
   - se analizan 30 frames por segundo (`--fps-proceso`; en un vídeo de 60 fps, uno de cada dos);
   - la pasada del balón usa OpenVINO si está instalado (`pip install openvino`; `--motor pytorch` para no usarlo), unas 1,5-2 veces más rápido; el modelo se exporta una vez a `models/`;
   - el vídeo anotado se escribe a 1920 px de ancho como mucho (`--ancho-salida`).

   Al terminar, el detector muestra cuánto tiempo se ha ido en cada etapa. En 4K sigue siendo lento (decenas de veces la duración del vídeo en un portátil): grabar en 1080p ayuda mucho.
   Con calibración: `--lineas-campo` dibuja las líneas proyectadas (para revisar que no se desvían), `--sin-minimapa` quita el minimapa y `--margen-campo` ajusta cuántos metros fuera de las líneas sigue contando alguien como jugador.

3. **Trayectoria del balón.** Lee `<nombre>_ball_candidates.csv` y escribe `<nombre>_ball_trajectory.csv` en la misma carpeta:

   ```powershell
   python src/ball_trajectory.py --candidates outputs/csv/prueba_ball_candidates.csv --calibracion data/mi_video_calibracion.json --video data/mi_video.mp4 --out-video prueba_trayectoria.mp4
   ```

## Archivos de salida (`outputs/csv/`)

| Archivo | Contenido |
|---|---|
| `<nombre>_detecciones.csv` | Una fila por jugador y frame: track, equipo, caja y posición del balón. Con calibración, también la posición en metros (`campo_x_m`, `campo_y_m`) |
| `<nombre>_tracks.csv` | Resumen por track: equipo, frames visto, duración. Con calibración, distancia recorrida y velocidad media y máxima |
| `<nombre>_frames.csv` | Resumen por frame: jugadores por equipo y si se detectó el balón. Con calibración, estado de la homografía y personas descartadas por estar fuera del campo |
| `<nombre>_ball_candidates.csv` | Todas las detecciones de balón (entrada de `ball_trajectory.py`). Con calibración, también su posición estabilizada (sin el movimiento de la cámara) |
| `<nombre>_ball_trajectory.csv` | Trayectoria final del balón (detectada o interpolada) |

Los CSV usan `;` como separador y coma decimal (se abren bien en Excel en español). El número de frame es siempre absoluto dentro del vídeo, aunque se use `--start-seconds`.

## Homografía: cómo funciona y límites

- El campo se modela en metros: `x` de 0 a `largo` (de una portería a otra) e `y` de 0 a `ancho` (de la banda de arriba a la de abajo del plano).
- La posición de un jugador es la de sus pies (centro inferior de la caja). La del balón supone que está en el suelo: si va por el aire, la posición en metros no es fiable.
- La cámara puede girar y hacer zoom: el movimiento se sigue con flujo óptico sobre el césped y el fondo (sin jugadores ni rótulos sobreimpresos), y se re-ancla cada 15 frames a las vistas calibradas. Si la cámara se desplaza de sitio (no solo gira), hay que calibrar de nuevo.
- La columna `homografía` de `_frames.csv` indica `anclado` (coincide con una vista calibrada), `seguimiento` (estimada desde el frame anterior), `perdido` (se reutiliza la última) o `sin_calibrar`.
- Las velocidades se suavizan (~0,5 s) y se ignoran saltos de más de 40 km/h, que son errores de proyección.

## Balón: cómo se elige la trayectoria

1. `detector.py` guarda todas las candidatas a balón con confianza baja (0,05), no solo la mejor de cada frame.
2. Con calibración, cada candidata se guarda también en coordenadas estabilizadas: las del primer frame calibrado, con el giro y el zoom de la cámara descontados. Los focos del estadio o las picas del campo, que el modelo confunde con el balón, se quedan quietos en esas coordenadas aunque la cámara se mueva.
3. `ball_trajectory.py` elimina lo que está quieto mucho tiempo en esas coordenadas y, además, las luces lejanas: candidatas casi quietas en la imagen durante ~1 s cuya proyección cae fuera del campo (un balón parado en un saque no se elimina porque cae dentro). Después busca la secuencia de candidatas más coherente con la velocidad máxima del balón (programación dinámica). Los parámetros se ajustan solos a la resolución y los fps del vídeo.

Revisión manual en 40 frames de un tramo de 20 s (uno cada 0,5 s) en vídeo 4K grabado de noche: el balón estaba bien localizado en 14 frames con el método anterior (960 px, sin estabilizar), en 34 con el actual analizando los 60 fps y en 30 analizando 30 fps (la opción por defecto, unas 2 veces más rápida). Es una muestra pequeña revisada a ojo, no una evaluación formal.

## Identidad de jugadores: unir tracks

El tracker pierde a un jugador cuando queda tapado o no se detecta durante medio segundo, y al reaparecer le da un ID nuevo: en un tramo de 20 s con unas 17 personas a la vista salían 139 tracks. Cambiar los parámetros de ByteTrack o descontar el movimiento de la cámara apenas cambia esto.

Con calibración, `detector.py` llama al final a `unir_tracks.py`, que une el final de un track con el comienzo de otro si son del mismo equipo, el hueco es de menos de 2 s y el jugador pudo llegar corriendo de un sitio al otro. Si hay otra opción casi igual de buena (varios compañeros juntos), no une: es preferible un ID partido a uno mezclado. Añade la columna `jugador_id` a `_detecciones.csv` y escribe `<nombre>_jugadores.csv` con distancia y velocidades por jugador. También se puede ejecutar aparte:

```
python src/unir_tracks.py --detecciones outputs/csv/prueba_detecciones.csv
```

Resultado en ese tramo: 139 tracks -> 113 jugadores; revisando a ojo 26 uniones, unas 22 eran correctas. Sin esta prudencia se llegaba a 62, pero un tercio de las uniones mezclaba a jugadores distintos. Las estadísticas por jugador todavía no son fiables; las de equipo, sí. Para identificar a un jugador durante todo el partido hará falta apariencia (dorsal) además de posición.
