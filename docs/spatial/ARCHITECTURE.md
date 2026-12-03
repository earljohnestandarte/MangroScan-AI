# Spatial architecture

```text
E57 source (preserved)
  -> app.spatial.e57
     -> dataset / scan / camera / scene / validation manifests
     -> original embedded cubemap JPEGs
     -> full-resolution transformed NPZ cache per scan (measurement)
     -> sampled binary PLY (browser display)
  -> FastAPI /api/v1/spatial
     -> background registration and status
     -> manifests and static assets
     -> persistent tree selections, measurements, species, export
  -> /spatial
     -> Pannellum cubemap viewer
     -> Three.js point-cloud viewer and assisted bounding selection
```

`SpatialRepository` uses atomic JSON replacement. Tree selection reads the full-resolution scan
caches. Height uses signed vertical elevation and robust endpoint percentiles, preserves both
endpoints, and records quality flags. Diameter uses a robust circle fit at a recorded elevation
and refuses geometrically unsupported results. `GrowthModelRegistry` is intentionally empty until
scientifically verified models are supplied.

The existing aerial inference services, authentication, storage, and legacy DNG utilities are
separate and unchanged.
