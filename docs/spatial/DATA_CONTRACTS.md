# Spatial data contracts

Uploaded datasets live under `SPATIAL_OUTPUT_DIR/datasets/<dataset-id>`. The standalone
reference dataset retains its legacy path `SPATIAL_OUTPUT_DIR/site-001`.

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

An uploaded dataset manifest also records `extraction_parameter_fingerprint`,
`extraction_identity` (source hash and byte count, preview limit, pipeline and tool versions),
and `extraction_artifact_sha256` (relative paths to SHA-256 hashes for the preview, cubemaps,
full-resolution scan caches, and extraction metadata). This fingerprints the extraction stage.
The named segmentation profile and tree provenance describe downstream results separately.
The worker verifies the full extraction inventory and every hash before reuse. Older entries
without this metadata are regenerated on the next extraction. Completed legacy outputs are
still readable. Dataset copies of cached artifacts are independent of the shared cache.
