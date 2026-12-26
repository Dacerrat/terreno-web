# TerrenoWeb

Editor de costas en tiempo real, en el navegador: dibuja cordilleras, cabos y calas, planta flores y brezo, y esculpe acantilados, arcos, farallones y cuevas 3D sobre un terreno volumétrico (SDF), con océano espectral FFT, nubes volumétricas 3D y cámara fotográfica. Three.js + WebGPU (TSL).

**▶ Pruébalo:** https://dacerrat.github.io/terreno-web/

![Playa del Silencio — TerrenoWeb WebGPU](docs/media/hero.jpg)

> Necesita un navegador con WebGPU: Chrome o Edge recientes (o Firefox/Safari con WebGPU activado) y aceleración por hardware.

[![Vuelo de dron sobre la Costa Asturiana: climas, horas y terreno creado en directo](docs/media/vuelo.webp)](https://dacerrat.github.io/terreno-web/media/vuelo.mp4)

**🎬 [Ver el vídeo con sonido](https://dacerrat.github.io/terreno-web/media/vuelo.mp4)** (41 s) · [Descargarlo en 4K a 60 FPS](https://github.com/Dacerrat/terreno-web/releases/tag/video-costa-asturiana). Todo lo que se ve sale del propio editor. Relieve: MDT, PNOA-LiDAR © Instituto Geográfico Nacional de España (CC BY 4.0 [scne.es](https://www.scne.es)).

![Esculpiendo farallones, arcos y acantilados en tiempo real sobre la Playa del Silencio](docs/media/demo.webp)

| | |
|---|---|
| ![Isla Brava: la cala](docs/media/cala.jpg) | ![El arco de Isla Brava al atardecer](docs/media/arco.jpg) |
| ![Tormenta atlántica con rayo sobre la Playa del Silencio](docs/media/storm.jpg) | ![Vista aérea del relieve real del IGN](docs/media/aerial.jpg) |
| ![Temporal desde el mar frente a los acantilados](docs/media/sea_gale.jpg) | ![Niebla marina matinal en el cabo](docs/media/fog.jpg) |

## Qué hace

- **Terreno volumétrico (SDF) con Dual Contouring (QEF)** de 768 × 768 m mallado por chunks en tiempo real, permitiendo arcos, cuevas, voladizos y filos rocosos afilados. Incluye LUT 3D de fractura kárstica (`64³`), reutilización *in-place* de buffers GPU y actualizaciones escalonadas para mantener altos FPS al esculpir.
- **Dos mapas**: **Isla Brava**, una isla inventada pequeña y llena de rincones (una cala al pie de un acantilado de 40 m, un pico, un arco, agujas, una ría y una barra de cantos hasta un islote), y la **Costa Asturiana**, la Playa del Silencio (Cudillero) con el relieve real del IGN. También se puede empezar en plano desde cero. En `SYS` hay un botón para ir a cada rincón.
- **Herramientas** (`1`–`9`), con sus ajustes siempre a la vista encima de la barra:
  - **Alzar**, **Excavar**, **Suavizar**, **Aplanar** y **Cuevas / 3D**, sobre cualquier superficie; `Shift` invierte.
  - **Rocas**: arco de piedra (dos clics), farallón, bufón, islote y gruta.
  - **Modelar**: erosión de agua, bancales, riscos y arrastrar.
  - **Relieves**: se dibuja una línea en el suelo y crece una **cordillera**, un **cabo** o un **valle**; con un clic, una montaña, una isla o una cala. Un motor de erosión les abre barrancos y acantilados. El último se sigue cambiando con los deslizadores, y `↻` lo rehace de otra manera.
  - **Plantas**: pinta prado, flores, brezo, helechos o suelo desnudo.
  - **Deshacer y rehacer** todo, con `Ctrl+Z` y `Ctrl+Y`.
- **Tiempo, hora, oleaje y lluvia en un panel propio**, y un **modo cine** (`H`) que oculta la interfaz y mueve la cámara con suavidad.
- **Interfaz de cámara de campo vintage (EN / ES)**: menú LCD estilo cámara digital retro gastada con 7 pestañas y **selector de idioma `EN | ES` en vivo** arriba a la derecha (inglés por defecto). La cámara no atraviesa el terreno.
- **Océano espectral FFT (GPU)** en 3 cascadas (`128×128`), refracción en espacio de pantalla con profundidad óptica Beer-Lambert, reflejos planares, Specular AA (Toksvig), frentes de rompiente con *swash* sincronizado sobre la arena mojada y **salpicaduras** contra las rocas.
- **Vegetación atlántica**: prado, tojo, brezo, helechos y flores que se reparten según el relieve, la pendiente y el abrigo. Las rachas de viento cruzan el campo en manchas: cada planta cede, se pasa un poco y vuelve, y el sonido sigue a la misma racha.
- **Luz, cielo y óptica fotográfica**: cielo físico Rayleigh/Mie + **nubes volumétricas 3D (Nubis)** con sombras proyectadas e IBL (PMREM), sombras solares en cascada (CSM), visibilidad del cielo sobre el SDF, ciclo día/noche opcional y suite de **Cámara & Óptica** en `PostFX` (GTAO, antialiasing temporal con reescalado, Bloom HDR, **AgX Punchy**, auto-exposición en cuevas, halation físico, velo solar, viñeteo $\cos^4$, nitidez a elegir entre cinco (pestaña `ÓPT`), distorsión de barril + aberración cromática opcionales y grano de sensor a 24 Hz).
- **Tiempo y hora a elegir**: despejado, nubes y claros, nublado, niebla, temporal o tormenta, a cualquier hora, hasta la noche cerrada. El sol se desplaza hasta la hora elegida y el objetivo se abre solo cuando falta luz. El oleaje va de la calma chicha al temporal violento, con el mar reventando contra la roca a más de veinte metros de altura. En la pestaña `CIELO` se ajusta cada valor por separado.
- **Volver al mapa original** (pestaña `MAPA`): quita todo lo esculpido en menos de un segundo, porque solo se rehacen los trozos cambiados. Otro botón restaura todas las opciones. Los dos se pueden deshacer.
- **Sonido con grabaciones reales** montado como en los juegos: un fondo de mar en cuatro direcciones, la orilla más cercana, cada rompiente, resaca de cantos y golpe contra la roca en el sitio y el momento en que se ve (con el retraso de la distancia), viento distinto en cada oído, hierba que suena con la racha que la mueve, gaviotas, grillos, lluvia y truenos. Los bucles no tienen costura y ninguna toma se repite dos veces seguidas. El acantilado tapa el mar, y cuevas y calas devuelven eco. Empieza al primer clic; `M` lo silencia y la pestaña `SONIDO` regula cada parte.
- **Niebla con volumen de verdad**: el aire que hay delante de la cámara se calcula en 3D (160×90×64 celdas), así que la niebla son bancos con huecos que el viento mueve, trepan por la costa y caen por los acantilados. El sol los ilumina por un lado, el relieve les da sombra y desde lo alto se ven como un mar de nubes. La bruma y las cortinas de lluvia salen del mismo volumen.
- **Tormenta de verdad**: la lluvia empapa roca, arena y plantas, corre por las paredes, llena charcos que reflejan el cielo y abre anillos en el agua, y no moja bajo arcos ni cuevas. A partir de dos tercios hay rayos: guía, descarga y réplicas, con la luz y las sombras que arrojan sobre la costa, el brillo en el mar y el trueno que llega según la distancia.
- **Hierba brizna a brizna** alrededor de la cámara: la gráfica elige cuáles se ven, las ensancha y aclara con la distancia y a unos 90 m deja paso a las matas pintadas. Se arquean, se tumban en remolinos, se mueven con las rachas y vuelven a crecer donde se esculpe.
- **Paisaje hasta el horizonte**: alrededor de los 768 m editables sigue la costa, con su oleaje, sus campos con setos y sus bosques, y tierra adentro las colinas crecen hasta la sierra.
- **Fluidez antes que píxeles**: con la resolución en automático se dibujan menos píxeles de los que tiene la pantalla y el antialiasing temporal pone el resto. Busca 120 FPS sin que se note en la imagen, y solo baja más si no llega a 60. En una RTX 4060 a 1440p ronda los 105–115.
- **Guardar y exportar**: autoguardado en IndexedDB, guardar/cargar escenas `.terreno` (también arrastrando archivos a la ventana) y exportación de la malla a `.glb` desde la pestaña `SYS`.

## Controles

| Acción | Control |
|---|---|
| Mover cámara | **WASD** + **Q/E** (o modo Órbita en `SYS`) |
| Mirar | **Clic derecho** y arrastrar |
| Esculpir / colocar formación | **Clic izquierdo** |
| Invertir pincel / Nivel playa (`Flatten`) | **Shift** |
| Cambiar de herramienta | **1–9** |
| Deshacer / rehacer | **Ctrl+Z** / **Ctrl+Y** |
| Modo cine (oculta la interfaz) | **H**; se sale con **H** o **Esc** |
| Radio del pincel | **`[`** y **`]`** |
| Cancelar arco (2 clics) | **Esc** o clic derecho |
| Silenciar | **M** |
| Pausar la simulación (la cámara sigue libre) | **P** o el botón ⏸ |

En móviles y tabletas:

| Acción | Dedos |
|---|---|
| Mirar | Arrastrar un dedo, con el ojo elegido en la barra |
| Volar | Palanca de la izquierda; **▲** y **▼** suben y bajan |
| Esculpir / colocar | Elegir herramienta y usar un dedo; volver a tocarla la suelta |
| Mirar y avanzar con una herramienta en la mano | Dos dedos: arrastrar y pellizcar |
| Tamaño, fuerza y opciones de la herramienta | Barra que aparece sobre las herramientas |
| Tiempo, hora, oleaje y lluvia | Botón de la nube |
| Salir del modo cine | Un toque |

Hace falta un navegador con WebGPU ([situación actual](https://web.dev/blog/webgpu-supported-major-browsers)): Chrome 121 con Android 12, o iOS 26, o posteriores. Los móviles usan una versión ligera (menos sombras, detalle más cercano y una malla rápida que se afina sola nada más cargar); se cambia en `SYS › Calidad` o con `?quality=light|full`.

### Parámetros de URL

- `?map=isla-brava` o `?map=playa-silencio` abre un mapa; `?map=karst`, la isla antigua.
- `?view=` abre directamente un rincón: `cala`, `pedrero`, `arco`, `agujas`, `barra`, `ria` o `pico` en Isla Brava; `playa`, `peninsula`, `acantilados` o `praderas` en la Costa Asturiana (p. ej. <https://dacerrat.github.io/terreno-web/?view=arco>).
- `?hora=` fija la hora solar inicial (`0–24`, p. ej. `?view=cala&hora=18.8`).
- `?weather=` elige el clima inicial (`clear`, `fair`, `overcast`, `fog`, `gale`, `storm`) y `?storm=` ajusta la intensidad de tormenta (`0–1`).
- `?fft=0` (olas Gerstner), `?spray=0` (sin salpicaduras), `?postfx=0` (sin postproceso) y `?cam=x,y,z,tx,ty,tz` (cámara exacta).

## Desarrollo

```bash
npm install
npm run dev        # servidor local con recarga (http://localhost:5173)
npm run build      # comprobación TypeScript + build de producción en dist/
```

Scripts de apoyo (Windows, Microsoft Edge headless con WebGPU):

- `node scripts/capture-benchmark.mjs <nombre> [puerto] [vista] [sculpt]`: captura un render determinista en `renders/` y mide FPS en reposo y esculpiendo. Con `BENCH_QUERY` se añaden parámetros (p. ej. `BENCH_QUERY="t=2.4&hora=19"` o `BENCH_QUERY="profile=1"` junto a `PROFILE_FILE=scripts/profile-parts.js`).
- `node scripts/gpu-bench.mjs [puerto] [vista] [ancho x alto]`: milisegundos de gráfica de cada pasada. Con `BENCH_FILE=scripts/gpu-bench-parts.js` dice cuánto cuesta cada cosa (suelo, plantas, mar, reflejo…), aunque otro programa esté usando la gráfica.
- `node scripts/record-demo.mjs [puerto] [carpeta]`: graba la demo animada (necesita `ffmpeg`).
- `node scripts/build-island.mjs`: vuelve a crear Isla Brava a partir de `scripts/island.ts`, donde están dibujados su costa, sus cumbres y sus valles.
- `node scripts/build-real-map.mjs`: crea un mapa con el relieve real de cualquier sitio de España.

### Estructura

```text
src/
  main.ts              arranque, escena y bucle de render WebGPU
  core/                HUD, cámara WASD/Órbita, menú LCD vintage, i18n (EN/ES), carga en paralelo, sincronía y guardado (.terreno/.glb)
  sdf/                 mundo SDF kárstico, LUT 3D de fractura, Dual Contouring QEF en varios hilos, mallas ligeras para la distancia
  terrain/             shader geológico cantábrico, texturas PBR y modo heightmap GPU
  sculpt/              pinceles, relieves con erosión, plantas pintadas y deshacer; también los ríos, apagados por ahora (`RIVERS` en core/features.ts)
  scene/               océano espectral FFT (GPU), lluvia, rayos, salpicaduras y el paisaje de alrededor
  render/              PostFX fotográfico (GTAO, Bloom, Halation, Glare, AgX Punchy, nitidez, antialiasing temporal, grano) y resolución automática
  lighting/            visibilidad del cielo y sombra del sol trazadas sobre el SDF
  audio/               mezcla 3D de las grabaciones (public/sounds) según lo que hay alrededor y lo que hace el mar
  atmosphere/          cielo físico, nubes volumétricas 3D, niebla marina, sol CSM, ciclo día/noche e IBL
  rocks/               rocas de orilla compactadas con LOD, escollos y bloques caídos
  vegetation/          hierba, matorral, helechos y flores, y el viento que los mueve
```

## Datos

El relieve de la Costa Asturiana (Playa del Silencio) procede del Modelo Digital del Terreno, PNOA-LiDAR © Instituto Geográfico Nacional de España, con licencia CC BY 4.0 ([scne.es](https://www.scne.es)).

Los sonidos salen de 72 grabaciones de campo de dominio público (CC0) de Freesound, tomadas del archivo de investigación [FSD50K](https://zenodo.org/records/4060432). La lista de autores está en [public/sounds/CREDITS.md](public/sounds/CREDITS.md) y `scripts/build-sounds.py` las corta, limpia y empalma.

## Publicar

Cada push a `main` ejecuta automáticamente [.github/workflows/deploy-pages.yml](.github/workflows/deploy-pages.yml), que compila `dist/` y despliega la rama `gh-pages` publicada en https://dacerrat.github.io/terreno-web/.
