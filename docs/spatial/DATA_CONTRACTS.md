# Spatial data contracts

Each ingested dataset is stored below `SPATIAL_OUTPUT_DIR/<dataset-id>` (default
`outputs/spatial/<dataset-id>`).

- `dataset-manifest.json`: source path, size, SHA-256, and child manifest names.
- `scan-manifest.json`: GUID/name, recorded and valid point counts, fields, `wxyz` pose,
  declared/observed bounds, and cache asset for each scan.
- `camera-manifest.json`: camera-to-scan association, pinhole intrinsics, pose, cubemap face,
  original JPEG asset, and orientation residual.
- `scene-manifest.json`: six ordered face assets and distance-derived nearby scenes.
- `point-cloud-manifest.json`: preview asset, counts, sampling stride, bounds, frame, vertical
  axis index, upward sign, and evidence.
- `validation-report.json`: independently decoded counts, E57 versions, orientation result, and
  outstanding operator checks.
- `trees.json`: persistent selections, provenance, species, measurements, quality, age status,
  validation status, and notes.

All coordinates are meters in the E57 global frame after applying the per-scan pose once. Static
preview geometry must not be used as the sole measurement input.
