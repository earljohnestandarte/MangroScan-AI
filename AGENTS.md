# Repository instructions

For spatial-module work, `docs/spatial/CURRENT_SCOPE.md` is the authoritative scope. Read it
before changing `app/spatial`, spatial API routes, spatial viewers, or spatial tests.

The active geometry source is ASTM E57. Do not reintroduce COLMAP, OpenMVS, SfM, MVS,
monocular-depth measurement, Gaussian Splatting, or new-model training as requirements.
The DNG decoder is retained only as a verified legacy ingestion utility.

Never present an unsupported species, age, height, or diameter value as verified. Preserve the
source E57 and use full-resolution geometry (not preview assets) for measurements.
