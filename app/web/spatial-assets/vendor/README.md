# Vendored spatial viewer libraries

- Pannellum 2.5.6 `build/pannellum.js` and `build/pannellum.css` from the published
  `pannellum@2.5.6` npm package. See `Pannellum-LICENSE.txt`.
- Three.js r170 `build/three.module.min.js`, `examples/jsm/controls/OrbitControls.js`
  and `examples/jsm/loaders/PLYLoader.js` from the published `three@0.170.0` npm
  package. See `Three-LICENSE.txt`.

The files are distributed unmodified and served from the same origin as the spatial
viewer. If the Three.js entry name changes, update the import map and its CSP hash.
