# TerrenoWeb

Editor de costa kárstica asturiana en tiempo real, en el navegador: esculpe acantilados, calas, arcos de piedra, farallones y cuevas sobre un terreno volumétrico (SDF), con océano espectral FFT, nubes volumétricas y cielo físico. Three.js + WebGPU.

**▶ Pruébalo:** https://dacerrat.github.io/terreno-web/

![Esculpiendo farallones, un arco, una cala y estratos en la Playa del Silencio](docs/media/demo.webp)

> Necesita un navegador con WebGPU: Chrome o Edge recientes (o Firefox/Safari con WebGPU activado) y aceleración por hardware.

| | |
|---|---|
| ![Playa del Silencio](docs/media/silencio.jpg) | ![Puente del Diablo](docs/media/diablo.jpg) |
| ![Vista aérea de la costa](docs/media/aerial.jpg) | ![Poza de Gulpiyuri](docs/media/gulpiyuri.jpg) |
| ![Bufones de Pría](docs/media/bufones.jpg) | ![Costa de Llanes](docs/media/pradera.jpg) |

## Qué hace

- **Terreno volumétrico (SDF)** de 768 × 768 m mallado con *Surface Nets* por trozos (chunks), que se rehacen mientras esculpes. Permite arcos, cuevas y voladizos de verdad, no solo subir y bajar un mapa de alturas.
- **Pinceles geológicos**: acantilado con estratos, cala/playa, suavizar, erosión, arco de piedra (2 clics), farallón alineado con la tectónica local y cueva/voladizo 3D.
- **Océano espectral FFT** con olas que crecen al llegar a la playa, líneas de rompiente y **salpicaduras** contra las rocas, **nubes volumétricas**, cielo físico con iluminación de entorno generada a partir del propio cielo y **hierba procedural**.
- **Luz y atmósfera**: sombras en cascada (nítidas de cerca, sin perder las lejanas), **visibilidad del cielo** calculada sobre el campo de distancias del terreno (cuevas, arcos y calas cerradas reciben menos luz del cielo y un poco de luz rebotada) y sombra del sol sobre el propio color del agua, **ciclo día/noche** opcional con la posición real del sol en Asturias, **niebla marina** baja sobre el agua y postproceso (oclusión ambiental GTAO, bloom, gradación de color y antialiasing SMAA), todo regulable en el panel.
- **Roca cantábrica**: estratos con escalones y juntas, franja intermareal con algas y percebes, líquenes por encima de la zona de salpicadura y variación de color a gran escala.
- **Lugares reales como punto de partida**: Puente del Diablo, Playa del Silencio, Poza de Gulpiyuri, Bufones de Pría y la costa de Llanes.
- **Mapa con relieve real**: la Playa del Silencio (Cudillero) construida con el modelo de elevaciones del IGN, con su costa y sus montes alrededor. Paredes de estratos verticales, playa de cantos y matorral que cambia de altura con el resguardo del viento: tojo, brezo, helecho, escoba, zarza y flores altas. Con la distancia se dibujan cada vez menos plantas, algo más anchas, hasta fundirse con un suelo pintado con esas mismas matas: la ladera nunca se queda pelada. Se abre en *Terreno & Pincel → Presets de mapa* o con `?map=playa-silencio`, y se esculpe y se guarda aparte de la isla.
- **Rendimiento**: las rocas pequeñas se dibujan con niveles de detalle según su tamaño en pantalla y se descartan fuera de la vista; la resolución de render es automática por defecto (solo baja si la escena cae de 60 FPS y vuelve a la nativa en cuanto hay margen) o fija al 100/85/70/50 % en *Cámara y Rendimiento*.
- **Guardar y compartir**: autoguardado en el navegador, archivos `.terreno` para guardar/cargar escenas (también arrastrándolos a la página) y exportación de la malla a `.glb` para Blender u otros motores.

## Controles

| Acción | Control |
|---|---|
| Mover cámara | **WASD** + **Q/E** |
| Mirar | **Clic derecho** y arrastrar |
| Esculpir / colocar | **Clic izquierdo** |
| Invertir pincel | **Shift** |
| Cambiar de pincel | **1–7** |
| Cancelar arco | **Esc** o clic derecho |

En el panel de la derecha están el tamaño y la fuerza del pincel, la geología, la atmósfera, el agua y la carpeta **Escena** (guardar, cargar, exportar, empezar de cero).

Puedes abrir directamente un punto de vista con `?view=`: `diablo`, `silencio`, `gulpiyuri`, `bufones` o `pradera`. Por ejemplo: <https://dacerrat.github.io/terreno-web/?view=gulpiyuri>

Con `?map=playa-silencio` se abre el mapa con relieve real, y con `?map=karst` la isla.

Con `?hora=` eliges la hora solar (de 0 a 24) con la que arranca la escena, por ejemplo `?view=diablo&hora=7` para un contraluz de mañana. Por defecto empieza a las 16:30, con el sol a unos 28°. El ciclo día/noche arranca apagado; se activa en *Atmósfera & Cielo → Ciclo día/noche*.

Otros parámetros: `?fft=0` (olas Gerstner en vez de FFT), `?spray=0` (sin salpicaduras), `?postfx=0` (sin postproceso) y `?cam=x,y,z,tx,ty,tz` (cámara exacta: posición y punto al que mira).

## Desarrollo

```bash
npm install
npm run dev        # servidor local con recarga
npm run build      # compila a dist/
```

Scripts de apoyo (Windows, usan Microsoft Edge en modo headless con WebGPU):

- `node scripts/capture-benchmark.mjs <nombre> [puerto] [vista]`: captura un render fijo en `renders/` y mide los FPS. Con la variable `BENCH_QUERY` se añaden parámetros, por ejemplo `BENCH_QUERY="t=2.4&hora=19"` (`t` congela el tiempo de la animación en ese segundo; por defecto 4.2).
- Perfilado: con `BENCH_QUERY="profile=1"` la captura mide además el coste real de un fotograma (renderizando seguidos, sin el límite de la pantalla). `PROFILE_FILE=scripts/profile-parts.js` apaga cada parte de la escena por turnos (agua, terreno, rocas, sombras, postproceso…) y dice cuántos ms cuesta cada una, y `PROFILE_CPU=1` lista las funciones que más tiempo de CPU gastan por fotograma.
- `node scripts/gpu-bench.mjs [puerto] [vistas] [resolución]`: benchmark de GPU, por ejemplo `node scripts/gpu-bench.mjs 5173 diablo,beach 2560x1440`. Mide los ms reales de cada pasada (timestamps de WebGPU), los triángulos por material y los FPS sin límite de pantalla. `BENCH_FILE=scripts/gpu-bench-parts.js` mide cuánto cuesta cada sistema, y `BENCH_ONLY="S:terreno,agua"` elige cuáles.
- `node scripts/build-real-map.mjs <nombre> <lat> <lon> [este] [norte]`: descarga el relieve de un sitio de España (servicio público del IGN) y lo convierte en un mapa en `public/maps/`. Para que aparezca en el panel hay que añadirlo a `src/core/maps.ts`.
- `python scripts/paint-turf.py`: pinta el césped corto de los prados (`turf_diff.webp` y `turf_nor.webp`). Necesita numpy, opencv y Pillow.
- `python scripts/paint-canopy.py`: pinta el matorral visto desde el aire (`canopy.webp`), con el que se dibuja el suelo donde las plantas quedan demasiado lejos para verse una a una. Necesita numpy, opencv y Pillow.
- `python scripts/paint-scrub-atlas.py`: pinta las plantas del matorral (`scrub_albedo.webp` y `scrub_normal.webp`). Necesita numpy, scipy, opencv y Pillow.
- `node scripts/record-demo.mjs [puerto] [carpeta]`: graba la demo animada (necesita `ffmpeg`).

### Estructura

```
src/
  main.ts              arranque, escena y bucle de render
  core/                HUD, cámaras, interacción con pinceles, sincronía del terreno, guardar/cargar
  sdf/                 mundo SDF kárstico, ruido, preset de la costa, arcos y farallones, mallado Surface Nets, mapas reales
  terrain/             modo heightmap clásico (GPU) y texturas del terreno
  scene/               océano FFT, agua del horizonte, espuma, salpicaduras
  render/              postproceso (GTAO, bloom, color, SMAA)
  lighting/            visibilidad del cielo y sombra del sol a nivel del mar (trazadas sobre el SDF)
  atmosphere/          cielo físico, nubes volumétricas, niebla marina, sol (sombras en cascada, ciclo día/noche), IBL
  rocks/               rocas de orilla, escollos, arcos del modo heightmap
  vegetation/          hierba procedural y matorral de los mapas reales
```

## Datos

El relieve de la Playa del Silencio procede del Modelo Digital del Terreno, PNOA-LiDAR © Instituto Geográfico Nacional de España, con licencia CC BY 4.0 ([scne.es](https://www.scne.es)). Se ha recortado y reducido a mallas de 5 y 25 m.

## Publicar

La web se sirve desde la rama `gh-pages`, que contiene `dist/` tras `npm run build`.
