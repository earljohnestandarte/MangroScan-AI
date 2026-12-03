# Spatial progress

Updated 2026-12-03 (Asia/Makassar).

## Completed

- Audited the repository. Existing FastAPI inference, aerial detection/species model, auth,
  JSONL storage, DNG utilities, spatial contracts, and tests were verified.
- Located the source at `datasets/realsee/site-001/point_cloud.e57` (the requested path used an
  underscore). Source size is 375,249,920 bytes; SHA-256 is
  `2c0fd31efecd43adde72dc4d62b7f85e681e8c826bdb44680a7c03d2f2935fff`.
- Installed PyE57 0.4.19 and implemented `app/spatial/e57.py`.
- Actual decode found ASTM E57 1.0, E57Format 3.1.1, 14 scans, 5,673,634 recorded and finite
  points, 84 embedded 2048 x 2048 JPEGs, and 14 complete cubemaps.
- Verified every face pose against scan coordinates. Maximum directional residual is below
  0.000002 degrees. Face directions are `f=-Z`, `r=-X`, `b=+Z`, `l=+X`, `u=+Y`, `d=-Y` in
  scanner coordinates. Quaternion order is `w,x,y,z`.
- Global bounds are approximately `[-29.422,-12.102,-2.425]` to
  `[24.290,30.869,16.552]` m. Scanner-trajectory ranges are `[9.183,14.321,1.003]` m, identifying
  global Z as vertical. Up-camera poses establish upward as negative global Z.
- Extracted all 84 original JPEGs, cached all full-resolution transformed scans, and created a
  472,803-point binary PLY with stride 12. First run took 7.4 seconds.
- Added interactive panorama/point-cloud UI, spatial APIs, persistent tree metadata, species
  assignment, export, height, robust diameter rejection, and safe unavailable age results.
- Persisted actual tree `tree-d87053195982`, manually bounded from the scan-00 front view:
  16,915 points; 4.119 m lower-bound height. The diameter result is unavailable because the fit
  RMS residual was 0.239 m, so it is not reported as DBH.

## Commands and test results

- `python -m pip install "pye57>=0.4,<1.0"` - passed.
- `python -m app.spatial.e57 ... --max-visualization-points 500000` - passed twice; second run
  reused extracted/cached assets.
- `pytest -q` before the E57 compatibility fix: 27 passed, 4 failed because the legacy default
  stage order included new E57 stages. The stage selection was corrected; rerun is pending below.
- `pytest -q` after the fix: 39 passed, 0 failed (one third-party deprecation warning).
- Targeted `ruff check` for all new/modified spatial modules and tests: passed.
- HTTP TestClient acceptance: viewer, dataset list, scenes, point-cloud manifest, tree list, sample
  cubemap JPEG, and binary PLY all returned 200; unauthorized tree creation returned 401; OpenAPI
  contains 14 spatial paths.
- `git diff --check`: passed (only expected Windows line-ending notices).

Generated output uses about 294 MB excluding the hard-linked 375 MB source: 84 cubemap JPEGs
total 220,357,108 bytes; 14 compressed full-resolution scan caches total 73,816,244 bytes; preview
PLY and manifests about 8.2 MB. The hard link preserves the source without duplicating disk blocks.

## Remaining limitations

- Browser interaction still needs operator acceptance testing; viewer libraries load from jsDelivr.
- Cubemap seam/roll, plumb direction, and metric distance remain explicit operator checks.
- The stored tree is a real-data assisted bounding selection, not a botanically verified complete
  instance. Its canopy is incomplete, so height is a lower bound.
- No scientifically verified age-growth model has been supplied; age correctly remains
  unavailable. SAM and automatic site-wide segmentation are not installed.
