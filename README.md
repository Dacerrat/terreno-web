# Galerna

**Esculpe costas en tiempo real, en el navegador.** Acantilados, cuevas, islas y montañas con mar, nubes, tormentas y vegetación, a más de 100 FPS en 1440p con una RTX 4060. Hecho con Three.js y WebGPU.

**▶ Pruébalo:** https://dacerrat.github.io/galerna/

![Playa del Silencio — Galerna WebGPU](docs/media/hero.jpg)

> Necesita un navegador con WebGPU: Chrome o Edge recientes (o Firefox/Safari con WebGPU activado) y aceleración por hardware.

[![Vuelo de dron sobre la Costa Asturiana: climas, horas y terreno creado en directo](docs/media/vuelo.webp)](https://dacerrat.github.io/galerna/media/vuelo.mp4)

**🎬 [Ver el vídeo con sonido](https://dacerrat.github.io/galerna/media/vuelo.mp4)** (41 s) · [Descargarlo en 4K a 60 FPS](https://github.com/Dacerrat/galerna/releases/tag/video-costa-asturiana). Todo lo que se ve sale del propio editor. Relieve: MDT, PNOA-LiDAR © Instituto Geográfico Nacional de España (CC BY 4.0 [scne.es](https://www.scne.es)).

![Esculpiendo farallones, arcos y acantilados en tiempo real sobre la Playa del Silencio](docs/media/demo.webp)

| | |
|---|---|
| ![Isla Brava: la cala](docs/media/cala.jpg) | ![El arco de Isla Brava al atardecer](docs/media/arco.jpg) |
| ![Tormenta atlántica con rayo sobre la Playa del Silencio](docs/media/storm.jpg) | ![Vista aérea del relieve real del IGN](docs/media/aerial.jpg) |
| ![Temporal desde el mar frente a los acantilados](docs/media/sea_gale.jpg) | ![Niebla marina matinal en el cabo](docs/media/fog.jpg) |

## Sobre mí

Soy **Daniel Cerrato**, desarrollador multiplataforma. Hago apps y las llevo hasta Google Play: la mía es [MemeCoop](https://memecoop.app), un juego de memes para grupos de amigos. También modelo y animo en Blender desde 2020, y de juntar las dos cosas, el código y el 3D, sale Galerna.

**👉 Mi portfolio: [dacerrat.github.io](https://dacerrat.github.io/)**, con mis proyectos, mi trayectoria y cómo contactar conmigo.

## Rendimiento

La idea es que se vea como un render y se mueva como un juego.

| RTX 4060, 2560 × 1440 | |
|---|---|
| **Fluidez** | **105–115 FPS** con la resolución automática |
| **Gráfica por imagen** | unos 5 ms a 1080p con todos los píxeles |
| **Primera carga** | unos 6 s, con el mundo ya montado |

Cómo se consigue:

- **Terreno en paralelo**: se malla en hasta 8 hilos, y al esculpir solo se rehacen los trozos tocados.
- **Menos píxeles, mismo detalle**: dibuja en torno al 67 % de los píxeles y el antialiasing temporal reconstruye el resto. La resolución se ajusta sola para buscar 120 FPS.
- **Nada de trabajo inútil**: el mar solo se dibuja donde se ve, la hierba la elige la propia gráfica y las mallas se aligeran con la distancia.
- **Carga solapada**: descargas, terreno y shaders avanzan a la vez.
- **Versión ligera para móviles**, que se activa sola.

Todo está medido: `scripts/gpu-bench.mjs` dice cuántos milisegundos cuesta cada parte de la escena.

## Qué se puede hacer

- **Esculpir** en 3D de verdad: alzar, excavar, suavizar, aplanar y abrir cuevas, con deshacer y rehacer.
- **Crear relieves** de un trazo: cordilleras, cabos, calas, islas y valles que un motor de erosión desgasta solo.
- **Colocar** arcos, farallones y grutas, y **pintar** prado, flores, brezo o helechos.
- **Cambiar el tiempo y la hora**: del día despejado a la tormenta con rayos, y de la calma al temporal.
- **Explorar dos mapas**: Isla Brava, inventada, y la Costa Asturiana, la Playa del Silencio con su relieve real.
- **Guardar** la escena, o exportarla a `.glb`.

## Por dentro

- **Terreno volumétrico** (SDF) con Dual Contouring, 768 × 768 m editables y costa hasta el horizonte.
- **Océano espectral** (FFT en la gráfica) con rompientes, espuma, refracción y reflejos.
- **Cielo físico**, nubes y niebla volumétricas, lluvia que moja y encharca.
- **Vegetación atlántica** que se reparte según el relieve y se mueve con las rachas de viento.
- **Sonido con grabaciones reales**, colocadas en 3D.

## Controles

| Acción | Control |
|---|---|
| Moverse y mirar | **WASD** + **Q/E**, y arrastrar con **clic derecho** |
| Usar la herramienta | **Clic izquierdo** (**Shift** la invierte) |
| Elegir herramienta y tamaño | **1–9**, y **`[`** **`]`** |
| Deshacer y rehacer | **Ctrl+Z** y **Ctrl+Y** |
| Modo cine, pausa y silencio | **H**, **P** y **M** |

En el móvil: un dedo mira o esculpe, dos dedos mueven la cámara y la palanca de la izquierda vuela.

<details>
<summary>Parámetros de URL</summary>

- `?map=isla-brava` o `?map=playa-silencio` abre un mapa.
- `?view=` va a un rincón: `cala`, `pedrero`, `arco`, `agujas`, `barra`, `ria` o `pico` en Isla Brava; `playa`, `peninsula`, `acantilados` o `praderas` en la Costa Asturiana.
- `?hora=` fija la hora (`0–24`), `?weather=` el tiempo (`clear`, `fair`, `overcast`, `fog`, `gale`, `storm`) y `?storm=` la tormenta (`0–1`).
- `?quality=light|full` elige la versión ligera o la completa.
- `?cam=x,y,z,tx,ty,tz` coloca la cámara. `?fft=0`, `?spray=0` y `?postfx=0` apagan olas, salpicaduras y postproceso.

</details>

## Desarrollo

```bash
npm install
npm run dev      # http://localhost:5173
npm run build    # comprueba los tipos y compila en dist/
```

Cada push a `main` publica la web. El código está en `src/`, repartido por temas (`sdf`, `sculpt`, `scene`, `render`, `atmosphere`, `vegetation`, `audio`…), y en `scripts/` están las herramientas para medir, capturar y crear mapas.

## Créditos

- **Relieve de la Costa Asturiana**: Modelo Digital del Terreno, PNOA-LiDAR © Instituto Geográfico Nacional de España, CC BY 4.0 ([scne.es](https://www.scne.es)).
- **Sonidos**: 72 grabaciones CC0 de Freesound, tomadas de [FSD50K](https://zenodo.org/records/4060432). [Lista de autores](public/sounds/CREDITS.md).
