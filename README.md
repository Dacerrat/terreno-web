# TerrenoWeb

Editor de terreno costero (acantilados, calas, arcos, farallones) en tiempo real con Three.js + WebGPU.

**Demo:** https://dacerrat.github.io/terreno-web/

> Requiere un navegador con WebGPU (Chrome / Edge recientes, o Firefox con WebGPU activado).

## Controles

- **WASD + Q/E**: mover cámara · **Clic derecho**: mirar
- **Clic izquierdo**: esculpir · **Shift**: invertir
- **1–7**: pinceles (Acantilado, Cala/Playa, Suavizar, Erosión, Arco, Farallón, Cueva)

## Publicar

La web se sirve desde la rama `gh-pages` (contenido de `dist/` tras `npm run build`).

## Desarrollo

```bash
npm install
npm run dev
```
