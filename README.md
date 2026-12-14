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
- **Océano espectral FFT** con espuma en la orilla, **nubes volumétricas**, cielo físico con iluminación de entorno generada a partir del propio cielo, sombras y **hierba procedural**.
- **Lugares reales como punto de partida**: Puente del Diablo, Playa del Silencio, Poza de Gulpiyuri, Bufones de Pría y la costa de Llanes.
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

## Desarrollo

```bash
npm install
npm run dev        # servidor local con recarga
npm run build      # compila a dist/
```

Scripts de apoyo (Windows, usan Microsoft Edge en modo headless con WebGPU):

- `node scripts/capture-benchmark.mjs <nombre> [puerto] [vista]`: captura un render fijo en `renders/` y mide los FPS.
- `node scripts/record-demo.mjs [puerto] [carpeta]`: graba la demo animada (necesita `ffmpeg`).

### Estructura

```
src/
  main.ts              arranque, escena y bucle de render
  core/                HUD, cámaras, interacción con pinceles, sincronía del terreno, guardar/cargar
  sdf/                 mundo SDF kárstico, ruido, preset de la costa, arcos y farallones, mallado Surface Nets
  terrain/             modo heightmap clásico (GPU) y texturas del terreno
  scene/               océano FFT, agua del horizonte, espuma
  atmosphere/          cielo físico, nubes volumétricas, sol, IBL
  rocks/               rocas de orilla, escollos, arcos del modo heightmap
  vegetation/          hierba procedural
```

## Publicar

La web se sirve desde la rama `gh-pages`, que contiene `dist/` tras `npm run build`.
