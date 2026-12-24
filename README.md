# TerrenoWeb

Editor de costa kárstica asturiana en tiempo real, en el navegador: esculpe acantilados, calas, mesetas, arcos de piedra, farallones, bufones, islotes y cuevas 3D sobre un terreno volumétrico (SDF), con océano espectral FFT, nubes volumétricas 3D, ecosistema vegetal PBR y cámara fotográfica. Three.js + WebGPU (TSL).

**▶ Pruébalo:** https://dacerrat.github.io/terreno-web/

![Esculpiendo farallones, un arco, una cala y estratos en la Playa del Silencio](docs/media/demo.webp)

> Necesita un navegador con WebGPU: Chrome o Edge recientes (o Firefox/Safari con WebGPU activado) y aceleración por hardware.

| | |
|---|---|
| ![Playa del Silencio — Mirador de tarde](docs/media/silencio.jpg) | ![Tormenta atlántica sobre la Playa del Silencio](docs/media/storm.jpg) |
| ![Vista aérea del relieve real del IGN](docs/media/aerial.jpg) | ![Temporal desde el mar frente a los acantilados](docs/media/sea_gale.jpg) |
| ![Niebla marina matinal en el cabo](docs/media/fog.jpg) | ![Playa de cantos y bloques caídos al atardecer](docs/media/beach.jpg) |

## Qué hace

- **Terreno volumétrico (SDF) con Dual Contouring (QEF)** de 768 × 768 m mallado por chunks en tiempo real, permitiendo arcos, cuevas, voladizos y filos rocosos afilados. Incluye LUT 3D de fractura kárstica (`64³`), reutilización *in-place* de buffers GPU y actualizaciones escalonadas para mantener altos FPS al esculpir.
- **Herramientas de esculpido y formaciones geológicas**:
  - **Alzar (`Raise`)** / **Excavar (`Dig`)**: añaden o quitan masa con estratos kársticos e inversión con `Shift`.
  - **Suavizar (`Smooth`)**: suavizado rápido multi-radio con kernel en anillo de 9 muestras.
  - **Aplanar (`Flatten`)**: crea mesetas planas en acantilados o nivela playas al ras del mar con `Shift + Clic`.
  - **Cuevas / 3D (`Caves / 3D`)**: empuja cornisas/voladizos o excava cuevas reales sobre `deltaSDF` con coste constante.
  - **Formaciones (`Formations`)**: **Arco de piedra** (2 clics con previsualización 3D), **Farallón procedural** (4 arquetipos alineados a la tectónica local), **Bufón / Sima**, **Islote costero** y **Gruta marina**.
- **Interfaz de cámara de campo vintage (EN / ES)**: menú LCD estilo cámara digital retro gastada con 8 pestañas (`BRSH`/`PINC`, `FORM`, `MAP`/`MAPA`, `SKY`/`TIEMPO`, `SEA`/`MAR`, `SOUND`/`SONIDO`, `OPT`/`ÓPT`, `SYS`), barra inferior de herramientas sin ruido visual y **selector de idioma `EN | ES` en vivo** arriba a la derecha (inglés por defecto).
- **Océano espectral FFT (GPU)** en 3 cascadas (`128×128`), refracción en espacio de pantalla con profundidad óptica Beer-Lambert, reflejos planares, Specular AA (Toksvig), frentes de rompiente con *swash* sincronizado sobre la arena mojada y **salpicaduras** contra las rocas.
- **Ecosistema vegetal PBR 2K (5 especies)**: prado verde asturiano, espigas doradas en colonias Voronoi, cobertura baja de trébol/musgo, helechos atlánticos y matorral volumétrico 3D de tojo/brezo con sombras reales, ondas de viento coherentes y sincronización automática al esculpir.
- **Luz, cielo y óptica fotográfica**: cielo físico Rayleigh/Mie + **nubes volumétricas 3D (Nubis)** con sombras proyectadas e IBL (PMREM), sombras solares en cascada (CSM), visibilidad del cielo sobre el SDF, ciclo día/noche opcional y suite de **Cámara & Óptica** en `PostFX` (GTAO, SMAA, Bloom HDR, **AgX Punchy**, auto-exposición en cuevas, halation físico, velo solar, viñeteo $\cos^4$, nitidez RCAS, distorsión de barril + aberración cromática opcionales y grano de sensor a 24 Hz).
- **Tiempo y hora a elegir** (pestaña `TIEMPO`): despejado, nubes y claros, nublado, niebla o temporal, a cualquier hora del día. El sol se desplaza hasta la hora elegida y el objetivo se abre solo cuando falta luz. El deslizador `Temporal` va de la brisa al temporal violento: crecen el viento, las olas y la espuma, y el mar revienta contra la roca a más de veinte metros de altura. Cada valor se puede ajustar luego por separado.
- **Volver al mapa original** (pestaña `MAPA`): quita todo lo esculpido en menos de un segundo, porque solo se rehacen los trozos cambiados. Otro botón restaura todas las opciones. Los dos se pueden deshacer.
- **Sonido con grabaciones reales** montado como en los juegos: un fondo de mar en cuatro direcciones, la orilla más cercana, cada rompiente, resaca de cantos y golpe contra la roca en el sitio y el momento en que se ve (con el retraso de la distancia), viento distinto en cada oído, hierba que suena con la racha que la mueve, gaviotas, grillos, lluvia y truenos. Los bucles no tienen costura y ninguna toma se repite dos veces seguidas. El acantilado tapa el mar, y cuevas y calas devuelven eco. Empieza al primer clic; `M` lo silencia y la pestaña `SONIDO` regula cada parte.
- **Niebla con volumen de verdad**: el aire que hay delante de la cámara se calcula en 3D (160×90×64 celdas), así que la niebla son bancos con huecos que el viento mueve, trepan por la costa y caen por los acantilados. El sol los ilumina por un lado, el relieve les da sombra y desde lo alto se ven como un mar de nubes. La bruma y las cortinas de lluvia salen del mismo volumen.
- **Temporal y tormenta con dos deslizadores** (pestaña `TIEMPO`): el primero sube el viento y el oleaje hasta que las olas revientan contra la roca; el segundo trae la lluvia, que empapa roca, arena y plantas, corre por las paredes, llena charcos que reflejan el cielo y abre anillos en el agua, y no moja bajo arcos ni cuevas. A partir de dos tercios hay rayos: guía, descarga y réplicas, con la luz y las sombras que arrojan sobre la costa, el brillo en el mar y el trueno que llega según la distancia.
- **Hierba brizna a brizna** alrededor de la cámara en el mapa real: la gráfica elige cuáles se ven, las ensancha y aclara con la distancia y a unos 90 m deja paso a las matas pintadas. Se arquean, se tumban en remolinos, se mueven con las rachas y vuelven a crecer donde se esculpe.
- **Lugares reales y mapa con relieve IGN**: vistas rápidas (*Puente del Diablo*, *Playa del Silencio*, *Poza de Gulpiyuri*, *Bufones de Pría* y *Costa de Llanes*) y mapa de la **Playa del Silencio (Cudillero)** construido con el modelo de elevaciones del IGN (`?map=playa-silencio`), con paredes de estratos verticales, bloques caídos al pie, playa de cantos con línea de algas/madera y matorral costero adaptado al viento.
- **Guardar y exportar**: autoguardado en IndexedDB, guardar/cargar escenas `.terreno` (también arrastrando archivos a la ventana) y exportación de la malla a `.glb` desde la pestaña `SYS`.

## Controles

| Acción | Control |
|---|---|
| Mover cámara | **WASD** + **Q/E** (o modo Órbita en `SYS`) |
| Mirar | **Clic derecho** y arrastrar |
| Esculpir / colocar formación | **Clic izquierdo** |
| Invertir pincel / Nivel playa (`Flatten`) | **Shift** |
| Cambiar de herramienta | **1–6** (atajos silenciosos) |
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
| Radio, nivel de playa, añadir o excavar | Barra que aparece sobre las herramientas |

Hace falta un navegador con WebGPU ([situación actual](https://web.dev/blog/webgpu-supported-major-browsers)): Chrome 121 con Android 12, o iOS 26, o posteriores. Los móviles usan una versión ligera (menos sombras, sin reflejo de la costa en el mar, detalle más cercano); se cambia en `SYS › Calidad` o con `?quality=light|full`.

### Parámetros de URL

- `?view=` abre directamente una vista: `diablo`, `silencio`, `gulpiyuri`, `bufones` o `pradera` (p. ej. <https://dacerrat.github.io/terreno-web/?view=gulpiyuri>).
- `?map=playa-silencio` abre el mapa con relieve real del IGN; `?map=karst` la isla kárstica.
- `?hora=` fija la hora solar inicial (`0–24`, p. ej. `?view=diablo&hora=7`).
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
- `node scripts/record-demo.mjs [puerto] [carpeta]`: graba la demo animada (necesita `ffmpeg`).

### Estructura

```text
src/
  main.ts              arranque, escena y bucle de render WebGPU
  core/                HUD, cámara WASD/Órbita, menú LCD vintage, i18n (EN/ES), pinceles, sincronía y guardado (.terreno/.glb)
  sdf/                 mundo SDF kárstico, LUT 3D de fractura, Dual Contouring QEF, arcos/farallones/bufones/islotes/grutas
  terrain/             shader geológico cantábrico, texturas PBR y modo heightmap GPU
  scene/               océano espectral FFT (GPU), agua del horizonte, espuma y salpicaduras
  render/              PostFX fotográfico (GTAO, Bloom, Halation, Glare, AgX Punchy, RCAS, SMAA, grano)
  lighting/            visibilidad del cielo y sombra del sol trazadas sobre el SDF
  audio/               mezcla 3D de las grabaciones (public/sounds) según lo que hay alrededor y lo que hace el mar
  atmosphere/          cielo físico, nubes volumétricas 3D, niebla marina, sol CSM, ciclo día/noche e IBL
  rocks/               rocas de orilla compactadas con LOD, escollos y bloques caídos
  vegetation/          ecosistema procedural PBR 2K de 5 especies con viento coherente
```

## Datos

El relieve de la Playa del Silencio procede del Modelo Digital del Terreno, PNOA-LiDAR © Instituto Geográfico Nacional de España, con licencia CC BY 4.0 ([scne.es](https://www.scne.es)).

Los sonidos salen de 71 grabaciones de campo de dominio público (CC0) de Freesound, tomadas del archivo de investigación [FSD50K](https://zenodo.org/records/4060432). La lista de autores está en [public/sounds/CREDITS.md](public/sounds/CREDITS.md) y `scripts/build-sounds.py` las corta, limpia y empalma.

## Publicar

Cada push a `main` ejecuta automáticamente [.github/workflows/deploy-pages.yml](.github/workflows/deploy-pages.yml), que compila `dist/` y despliega la rama `gh-pages` publicada en https://dacerrat.github.io/terreno-web/.
