# Spatial progress

Updated 2026-12-11 (Asia/Makassar).

## 2026-12-11 - Independent end-to-end E57 verification

- An authorized operator uploaded the real Site 001 E57, Laravel queued the dataset, and PostgreSQL
  persisted the results. A subsequent cold extraction and verified cache hit completed for the same
  dataset. Chrome rendered the point cloud, selected a tree and opened its measurement controls,
  and navigated to the next panorama scene. See the [audit](INDEPENDENT_E57_AUDIT.md) for comparisons,
  regression results and the remaining release gates, and the [handover](E57_INTEGRATION_HANDOVER.md)
  for startup and reproduction.

## 2026-12-11 - Independent audit: enforce extraction provenance

- Identified that the old extraction cache accepted matching input metadata and existing files
  without checking the contents of its point cloud, scan caches, or cubemaps. It could also
  reuse stale files inside the dataset directory on retry.
- The cache now fingerprints the verified E57 input, extraction parameters and exact versions,
  and verifies a persisted SHA-256 inventory. A cache miss extracts into an empty workspace.
  The worker preserves a rejected cache directory for inspection and publishes its replacement
  only after complete extraction. Dataset outputs use independent copies of cache artifacts.
- The spatial requirements pin the tested PyE57, NumPy and SciPy versions. See
  [data contracts](DATA_CONTRACTS.md) for the new extraction provenance fields.

## 2026-12-11 - Independent audit: uploaded-dataset read isolation

- Reproduced that dataset-specific analysis and preview artifacts for Laravel-managed `sd-*`
  workspaces were readable directly from FastAPI without the internal API key.
- Added a shared read-access dependency to every dataset-aware spatial API route and the
  `/outputs/spatial/{dataset_id}/...` artifact route. Uploaded datasets now require `X-API-Key`;
  the explicit `site-001` reference dataset remains public for the standalone `/spatial` parity
  viewer and is configurable through `SPATIAL_PUBLIC_DATASET_IDS`.
- Unauthenticated dataset enumeration now returns only explicitly public reference datasets.
- Verified with `python -m pytest tests/test_spatial_pipeline_upload.py
  tests/test_spatial_browser.py -q` (`5 passed`, `4 skipped`) and live checks: unauthorized
  uploaded analysis/artifact requests return `401`, the authenticated Laravel proxy returns
  `200`, and public `site-001` analysis remains available.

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
  0.000002 degrees. With E57 camera forward along local −Z, the viewing directions in scanner
  coordinates are `f=+Z`, `r=+X`, `b=-Z`, `l=-X`, `u=-Y`, `d=+Y`. Quaternion order is
  `w,x,y,z`.
- Global bounds are approximately `[-29.422,-12.102,-2.425]` to
  `[24.290,30.869,16.552]` m. Scanner-trajectory ranges are `[9.183,14.321,1.003]` m, identifying
  global Z as vertical. Up-camera poses, interpreted using the E57 forward direction, indicate
  positive global Z as up.
- Extracted all 84 original JPEGs, cached all full-resolution transformed scans, and created a
  472,803-point binary PLY with stride 12. First run took 7.4 seconds.
- Added interactive panorama/point-cloud UI, spatial APIs, persistent tree metadata, species
  assignment, export, height, robust diameter rejection, and safe unavailable age results.
- Persisted actual tree `tree-d87053195982`, manually bounded from the scan-00 front view,
  containing 16,915 points. Its historical 4.119 m lower-bound height used the earlier vertical
  convention. The browser preserves the stored value and asks for endpoint review. The
  diameter result is unavailable, with a fit RMS residual of 0.239 m.

## Commands and test results

- `python -m pip install "pye57>=0.4,<1.0"` - passed.
- `python -m app.spatial.e57 ... --max-visualization-points 500000` - passed twice; second run
  reused extracted/cached assets.
- `pytest -q` before the E57 compatibility fix: 27 passed, 4 failed because the legacy default
  stage order included new E57 stages. The stage selection was corrected.
- `pytest -q` after the fix: 39 passed, 0 failed (one third-party deprecation warning).
- Targeted `ruff check` for all new/modified spatial modules and tests: passed.
- HTTP TestClient acceptance: viewer, dataset list, scenes, point-cloud manifest, tree list, sample
  cubemap JPEG, and binary PLY all returned 200; unauthorized tree creation returned 401; OpenAPI
  contains 14 spatial paths.
- `git diff --check`: passed (only expected Windows line-ending notices).

Generated output uses about 294 MB excluding the hard-linked 375 MB source: 84 cubemap JPEGs
total 220,357,108 bytes; 14 compressed full-resolution scan caches total 73,816,244 bytes; preview
PLY and manifests about 8.2 MB. The hard link preserves the source without duplicating disk blocks.

## Browser diagnosis and repair

- Reproduced the blank page in Chrome against local Uvicorn. HTML, Pannellum CSS and JS returned
  200. The inline viewer script stopped at `Unexpected token '}'` because an extra closing
  brace followed the Three.js initialization function. No scene or tree requests ran and
  Chrome observed zero options and canvases. Direct probes returned the existing scene,
  point-cloud and tree JSON with HTTP 200. Evidence is in `outputs/spatial-validation/before.json`.
- `app/web/spatial.html` and `app/web/spatial-assets/viewer.js` initialize scenes and trees
  independently from the rendering libraries. The UI reports API, asset, dependency and
  graphics errors and exposes retry actions. `point-cloud.js` loads the real RGB PLY, fits the
  camera to its bounds, supports orbit, resize and point picking, and highlights the stored
  selection using both its bounds and scan IDs.
- `app/main.py` serves pinned, MIT-licensed Pannellum 2.5.6 and Three.js r170 locally under
  a same-origin CSP. Spatial preview URLs serve cubemap JPEGs and the binary PLY, with resolved
  path checks. Raw E57 and scan caches stay outside these routes.
- The first render exposed an inverted view. `app/spatial/e57.py` and
  `app/spatial/trees.py` account for the [E57 pinhole camera forward direction](https://e57-3d-imgfmt.sourceforge.net/bestCoordinates.html).
  Old manifests are interpreted on read. The original images, PLY, point caches and tree
  record were reused without regeneration.
- Chrome received successful responses for the manifests and PLY, and the first scene's six
  JPEGs. All 84 JPEG URLs returned JPEG MIME types and valid magic bytes through range
  requests. Invalid tree mutation credentials returned 401. An authenticated save persisted
  after reload in a temporary Site 001 copy, with production tree data kept intact.
- Browser evidence is in `outputs/spatial-validation/`: `panorama.png`, `point-cloud.png`,
  `highlighted-tree.png`, `tree-measurement.png`, `panorama-mobile.png` and
  `missing-cubemap.png`. The suite logs console and network results in `browser-log.json`
  and Uvicorn output in `server.log`.
- The two Playwright tests passed on real Chrome/WebGL. They checked panorama and RGB geometry
  pixels, compared all six first-scene viewing directions against their JPEGs, verified rotation,
  zoom, navigation, point picking and save persistence, and exercised missing assets, a missing
  dataset, a missing viewer dependency and disabled WebGL. The healthy rendering run had zero
  uncaught exceptions or failed network requests. Chrome emitted software rendering performance
  warnings during screenshot capture and the intentional invalid-key request logged HTTP 401.
- The existing backend suite passed all 39 tests. The two opt-in browser tests were skipped by
  the default run. Targeted Ruff, Node syntax checks and `git diff --check` passed.

### Reproduce the browser tests

Reuse the processed `outputs/spatial/site-001` directory, including the stored tree and
per-scan caches. With Google Chrome installed, run:

```powershell
python -m pip install playwright
$env:SPATIAL_BROWSER_ACCEPTANCE='1'
python -m pytest tests/test_spatial_browser.py -v
Remove-Item Env:SPATIAL_BROWSER_ACCEPTANCE
python -m pytest -q
```

The tests launch the documented Uvicorn entry point on an available local port and use
Chrome's software WebGL backend. Use `SPATIAL_BROWSER_CHANNEL=msedge` to run with Edge.

## Individual tree instance segmentation milestone

- Added `app/spatial/segmentation.py`. A picked stem seeds 22 cm horizontal sections, DBSCAN
  clustering, local-terrain base estimation, and upward region growing. The link envelope is wider
  near the base for prop roots/co-stems and expands conservatively above the stem. Crown radius and
  maximum height remain operator controls. The proposal records its parameters and limitations.
- Full-resolution memberships are atomic NPZ files under `tree-memberships/`, encoded as E57 scan
  ID plus original full-resolution scan-cache point index. `trees.json` stores only membership
  metadata/checksum, stable tree IDs, colors, measurements, and validation state. The sampled PLY
  remains visualization-only.
- Active memberships are checked for exact provenance-key intersections. A conflicting create/add
  is rejected unless the request explicitly allows an ambiguous assignment. The actual active
  Site 001 memberships have zero pairwise overlap.
- Added manual spherical add/remove brushes, split, merge, logical tree removal, and membership-
  aware height/diameter loading. Edits keep the target tree ID, invalidate stale measurements, and
  remain unverified until an operator reviews them.
- Integrated pretrained SAM 2.1 Tiny through the installed Ultralytics prompt interface. It loads
  lazily from `SPATIAL_SAM_MODEL_PATH` (default `sam2.1_t.pt`) and accepts positive/negative pixels,
  an XYXY box, or both on an original 2048 x 2048 E57 cubemap JPEG. The saved mask is projected
  only onto that scan's full-resolution E57 points. A 12 cm 3D mask-support envelope constrains the
  geometric proposal so touching stems do not merge solely through an overlapping image/crown.
- The browser exposes point/box image prompts, distinct persistent instance colors, stem-seeded
  creation, per-tree selection, add/remove brushes, split, merge, and removal. A separate preview
  response maps full-resolution membership indices to the existing stride-12 PLY; it does not
  become a measurement source.

### Actual Site 001 proposals

Three distinguishable stems visible in the scan-00 front cubemap were prompted independently and
persisted as operator-review proposals. These are evidence that the workflow functions on actual
data, not claims of botanical completeness or segmentation accuracy:

| Tree ID | Color | Full-resolution points | Source | Status |
| --- | --- | ---: | --- | --- |
| `tree-a14e2c5a0fd7` | blue `#57c7ff` | 1,160 | scan 00 + SAM/geometric prompt | assisted, unverified |
| `tree-ed8f95b5e1c3` | lime `#d7f45b` | 2,394 | scan 00 + SAM/geometric prompt | assisted, unverified |
| `tree-a3f4daa7d84d` | purple `#c77dff` | 1,266 | scan 00 + revised SAM/geometric prompt | assisted, unverified |

The first right-stem proposal overlapped the center assignment by 13 provenance points and was
rejected. A tighter box plus positive/negative prompts produced the stored non-overlapping right
proposal. The earlier broad diagnostic proposal is logically removed and hidden from the active
viewer, preserving its ID/history without assigning its points.

Actual evidence is in `outputs/spatial-validation/`:

- `sam-left-stem.jpg`, `sam-center-stem.jpg`, and `sam-right-stem.jpg` show the masks on the original
  cubemap, including the operator's positive/negative prompts and box.
- `segmented-instances.png` shows all active tree colors in the real point cloud and persistent tree
  list.
- `segmentation-edit.png` shows a selected blue instance after a persisted remove-brush edit in the
  isolated browser-test dataset.

### Verification

- Default suite: 42 passed and 2 opt-in browser tests skipped; one existing third-party Starlette
  deprecation warning.
- Segmentation unit tests: stem section/region growing, separate membership persistence, exact
  overlap rejection, distinct preview colors, manual removal, merge identity, and SAM mask-to-E57
  projection passed.
- Opt-in actual-data Chrome suite: 2 passed. It verified three exact instance colors, selected all
  three actual proposals, persisted a brush edit across reload, and retained the earlier panorama,
  point-cloud, asset-error, and WebGL checks.
- Ruff passed for the modified Python modules/tests. Node syntax checks passed for both viewer
  modules. Active Site 001 pairwise membership intersections are all zero.

## Calibrated panorama and point-cloud association

- Both the SAM prompt service and the panorama association use the E57 pinhole calibration.
  The caches are already in the E57 world frame. World-to-camera subtracts the camera position
  and applies the inverse of the normalized local-to-world `w,x,y,z` quaternion. Camera
  forward is local `-Z`. The Realsee JPEG pixel coordinates use the recorded principal point
  and separate `focalLength / pixelWidth` and `focalLength / pixelHeight` scales, with rows
  increasing downward.
  The 84 camera poses were checked against their associated scan poses for face direction and
  roll, including both polar faces. See the [E57 coordinate conventions][e57-coordinates]
  and [Pannellum cubemap order][pannellum-cubemap].
- The scene endpoint is `GET /api/v1/spatial/datasets/{dataset_id}/scenes/{scene_id}/tree-observations`.
  Each mask is supported by full-resolution owned geometry and foreground returns from that view.
  An 8-pixel depth grid rejects returns more than 75 mm behind the nearest measured return.
  For alternate stations, a local return needs a 3D match within 100 mm of an existing
  member. Competing matches within 25 mm of each other and cells with conflicting owners are
  transparent. The observation also needs at least 25 distinct member returns, 10 image cells,
  and 0.30 m of 3D extent. Scenes with insufficient support show an explicit empty state,
  and the endpoint returns the evidence or rejection reason when available.
- The viewer clips source SAM masks to those supported cells. It can also show cells that have
  geometric support alone. A prompted mask from another scene can be linked to a selected
  tree using the authenticated `POST /trees/{tree_id}/image-observations` dataset route.
  The selected tree must account for at least 75% of its mask's visible returns with known
  ownership and 35% of all visible returns inside the mask. Only one tree can qualify.
  The link stores the mask ID, image and scan/camera provenance, source membership checksum,
  and the evidence at link time. It is evaluated against the current memberships when displayed.
  When creating a new assisted segment, the stem grow must also support the prompted geometry
  before mask points can be included. Detached mask patches leave membership unassigned.
- The panorama uses the original cubemap pixel coordinates through pan and zoom. Clicking a
  colored mask or tree label selects the same ID in the point cloud. Picking colored cloud
  points selects their ID in the panorama. **Show in panorama** centers a supported observation
  and can return to the original scan. Controls toggle overlays and labels and adjust opacity.
  A tree receives at most one visible label per viewport, even when observed on several faces.
  Projecting or linking an observation leaves the tree membership intact. New assisted
  segments with substantial close surface overlap across stations report a possible duplicate
  and identify the existing tree for review.

### Site 001 verification

- Six manually identified landmark patches covered a sack, trunk knot, wood and bamboo platforms,
  and a rock in scans 00, 01, and 07. Local E57 RGB-to-JPEG alignment searched ±24 pixels in
  2-pixel steps. Best translation was 0–5.7 pixels on the 2048-pixel originals. This is local
  patch alignment across four faces, with no calibration fit or claim of survey accuracy.
  The search windows, return counts, and offsets are in
  `outputs/spatial-validation/association-landmark-alignment.json`.
- Scan 00 front shows three distinct existing tree IDs. The blue tree
  `tree-a14e2c5a0fd7` also has a linked SAM mask on scan 07 left
  (`prompt-b882b8ded37e`). Its 633 visible scan-07 returns correspond to 271 distinct
  scan-00 members with a 17.7 mm median 3D matching distance. Of the candidate geometry
  in that face, 54 returns were behind nearer measured surfaces. The identical mask submitted
  for the neighboring lime tree returned HTTP 409. Scan 02 had insufficient visible support
  for a linked observation. The blue tree kept its ID and the checksum of its 1,160-point membership.
- Browser artifacts are under `outputs/spatial-validation/`:
  `association-panorama.png`, `association-point-cloud.png`, `association-second-station.png`,
  and `association-mobile.png`. The browser test also compares the live source-face overlay
  with a known JPEG cell, exercises opacity and visibility controls, and checks selection,
  scene navigation, and ID persistence across reload.
- The full suite with `SPATIAL_BROWSER_ACCEPTANCE=1` passed all 49 tests, including
  source and side-face pixel checks in Chrome, the actual landmark check, and synthetic
  occlusion, ambiguous-mask, detached-mask, and cross-station duplicate cases. Ruff,
  JavaScript syntax, and `git diff --check` passed. The source E57 SHA-256 still matches
  the ingestion manifest.

[e57-coordinates]: https://e57-3d-imgfmt.sourceforge.net/bestCoordinates.html
[pannellum-cubemap]: https://pannellum.org/documentation/api/

## Metric tree height and horizontal trunk diameter

- Rechecked the Cartesian metre convention against [libE57 documentation][e57-metres].
  The original E57 was decoded read-only for 1,560 sampled rows across scans 00, 07 and 13.
  Applying each scan's recorded pose reproduced its cached coordinates within 0.000001 m
  per component. This checks the cache transform and scale factor. Physical scale accuracy
  still needs independent reference dimensions. The scanner trajectory and all 14
  up-facing camera poses support positive global Z as vertical.
- Height uses the highest densely supported return in the stem-connected membership.
  A local plane estimated from low returns in cells around the stem supplies an automatic
  base when the ground surrounds the stem and agrees with its lower returns. The result
  stores point support, rejected membership returns, ground fit quality, endpoints and
  source rows when the endpoints are measured returns. A manual base uses local measured
  geometry. A manual top uses the selected tree membership. The API snaps each pick to an
  eligible full-resolution return within 12 cm.
- A supported visible span is a lower-bound estimate while canopy coverage is unconfirmed.
  A complete estimate requires both manual endpoints and explicit operator canopy review.
  Missing eligible endpoints produce an unavailable result with diagnostics. For a lower
  bound, the local base must still be reviewed, especially when roots or clutter obscure it.
- The diameter tool accepts a picked elevation or an entered height above the local base.
  It fits a robust circle to an 8 cm horizontal slice of the connected tree and checks the
  sections 12 cm above and below. A numeric result requires 78% inliers, at least 245° of
  angular coverage, at least eight occupied angle bins and satisfactory residuals and
  neighboring profiles. Failed sections retain their elevation, protocol and diagnostics.
  Results are labeled horizontal diameter at the recorded elevation. Field protocol review
  may require a section above root deformation. See the [FAO field guidelines][mangrove-diameter].
- The selected tree card exposes the two endpoint picks, canopy review, and section elevation.
  The point cloud shows the vertical measurement line, a connector to the actual top point,
  and a length label. An accepted diameter shows its fitted section and elevation label.
  Updating the base invalidates the previous diameter.

### Site 001 same-cloud review

Manual endpoints were selected from full-resolution scan-00 returns inspected against
the calibrated front image. Measurements and source row indices were saved in the active
dataset. The targets are visible stem/branch returns below the full crowns.

| Tree | Automatic height | Manual visible span | Scan-00 base / top rows |
| --- | --- | --- | --- |
| `tree-a14e2c5a0fd7` | Unavailable, local ground failed the automatic surrounding-ground check | 3.428 m lower-bound estimate | 96077 / 203148 |
| `tree-ed8f95b5e1c3` | 2.967 m lower-bound estimate | 2.702 m lower-bound estimate | 95698 / 47925 |
| `tree-a3f4daa7d84d` | Unavailable, no stem-connected canopy endpoint | — | — |

The lime tree's manual estimate was 0.265 m shorter than its automatic estimate. The blue
tree's base was obscured by a sack, so the manual pick uses adjacent ground as a proxy.
The automatic top for that tree was 0.102 m higher than the manual pick. Both comparisons
use the same capture, so field measurements would be needed to establish accuracy.
No diameter value was saved for the two measured trees. At 1.3 m above the selected bases,
the blue section had 18 inliers, about 36° of coverage and 9.8 mm radial RMS. The lime
section had 42 connected returns but insufficient circular consensus.

Review images are in `outputs/spatial-validation/measurement-endpoint-review.png` and
`outputs/spatial-validation/metric-height-viewer.png`.

The full suite with `SPATIAL_BROWSER_ACCEPTANCE=1` passed all 53 tests. Coverage includes
the real E57 pose/cache comparison, simulated sloping terrain and detached returns,
complete-canopy operator review, full and partial trunk rings, irregular and multiple
stems, and Chrome endpoint/elevation picking and persistence. Targeted Ruff, JavaScript
syntax checks and `git diff --check` passed.

[e57-metres]: https://asmaloney.github.io/libE57Format-docs/d2/db9/structe57_1_1_data3_d_points_data__t.html
[mangrove-diameter]: https://www.fao.org/4/ap428e/ap428e00.pdf#page=160

### Multi-station diameter follow-up

The default 1.3 m section has limited surface coverage in the original membership. In the
selected tree's measurement tools, **Find supported section** checks nearby heights using
full-resolution returns from stations with existing visible geometric support for the tree.
The search starts from a supported arc on the segmented stem, excludes points near competing
memberships, and tests the central section plus two adjacent 8 cm sections centered 9 cm away.
At least three contributing stations must each have five inliers and pass independent
station-omission refits. The existing central coverage and residual gates still apply.

The saved blue tree `tree-a14e2c5a0fd7` has an experimental **0.119 m horizontal diameter
at 2.03 m above the recorded local base**. The central section had 97 fit inliers out of
111 returns, 322° of circular coverage, and 5.2 mm radial RMS. Scans 00, 01, 06, 07, 08 and
09 contributed inliers. Five station omissions passed, with a maximum radius change of
3.6 mm. The record includes the section elevation and source scan/cache rows. The local
base remains a nearby ground proxy. The lime tree still had insufficient support for a new
diameter. The original full-resolution cache, tree memberships and source E57 were reused.
The saved source rows reproduce the reported section residual. All 53 tests passed with
Chrome acceptance enabled, including the new section-search action and diameter label.
The browser screenshot is `outputs/spatial-validation/metric-diameter-viewer.png`.

## Manual tree segmentation pass (2026-12-04)

Reviewed the 56 side-facing Site 001 cubemap images. Saved 15 additional tree instances
from scans 02, 04, 05, 06, 09, 10, 12, and 13, bringing the local dataset to 19 active
trees. The new memberships contain 23,528 full-resolution E57 source rows. Each new
instance has a persistent ID, a distinct viewer color, and a saved polygon on its
original calibrated image. The polygon was traced by hand around visible woody surfaces.
The existing stem-seeded selection and depth visibility checks constrained the saved rows.

The verification pass reopened the records and their membership assets, checked for
duplicate source rows across active trees, and confirmed that all 15 new instances have
both sampled point-cloud overlays and direct E57 support on their source panoramas.
Review images are `outputs/spatial-validation/manual-tree-segments-1.jpg` and
`outputs/spatial-validation/manual-tree-segments-2.jpg`. The ID, source scan and face
for every reviewed instance are recorded in
`outputs/spatial-validation/manual-tree-segments.json`. The Chrome screenshots are
`outputs/spatial-validation/manual-tree-panorama.png` and
`outputs/spatial-validation/manual-tree-point-cloud.png`. The Chrome-enabled test
suite passed.

Some views showed the same stem from another station or lacked enough returns to
separate adjacent stems. Those candidates were left out. The saved surfaces are
partial, especially where foliage, the slope, or another stem obscures the base and
crown. The new records are pending field validation, with no new species, height,
diameter, or age estimates recorded.

## Extended manual review and measurements (2026-12-04)

Traced five additional usable views containing 2,472 full-resolution E57 returns. The
cross-station review showed that the sinuous scan-11 branch continues a tree already
segmented in scan 09. Merged its 125 source rows into `tree-136f21821ed7` and retained
the scan-11 record as merge provenance. Site 001 now has 23 active trees, including the
historical bounding-box record. The 20 hand-traced masks cover 26,000 original source
rows and the active records have distinct colors and no duplicate source-row assignments.
The new evidence is in `outputs/spatial-validation/manual-tree-segments-3.jpg`.

- 17 trees have height lower bounds under the current vertical convention. The historical
  4.119 m result remains flagged for axis review.
- Five trees lack a supported ground endpoint. All 22 explicit memberships have a
  measured observed vertical span. The viewer shows this span when height is unavailable.
  The span covers the central 90% of elevations among locally supported membership
  returns and remains interpretable when the base or crown is obscured.
- Two trees have experimental horizontal trunk diameters. `tree-a14e2c5a0fd7` is 0.119 m
  at 2.03 m above the recorded local base. `tree-478ec4e527bd` is 0.212 m at 2.23 m above
  its recorded local base. Additional alternate-height fits did not meet the existing
  angular coverage, adjacent-section and cross-station checks.
- Species and ages remain unassigned. The supplied dataset contains no field
  identifications and the growth model registry is empty.

The active-tree measurement table is
`outputs/spatial-validation/site-001-tree-measurements.csv`. The active record and
overlay checks reopened the saved memberships and verified the source-image links and
direct returns. Chrome-enabled tests passed, including a base-pick regression for a
stem segment that starts above its visible ground contact. A separate Chrome check
confirmed all 23 cards display the saved values before any tree is selected and
after reload. See `outputs/spatial-validation/site-001-measurement-coverage.png`.

## Cross-view measurement follow-up (2026-12-04)

Reprojected seven hand-traced alternate views against the existing stems and added
5,299 previously unowned full-resolution source rows to three existing tree IDs.
Each supplemental region retains its original calibrated image, mask, and source
rows. Site 001 still has 22 explicit tree memberships and one legacy selection.
The current height lower bounds for the three expanded stems are 5.682 m
(`tree-894fff014da0`), 2.985 m (`tree-1b765497454c`), and 2.299 m
(`tree-f07b4eee5ed3`).

Four trees now have experimental horizontal trunk diameters. Two new sections
passed the existing fit and adjacent-section checks:

- `tree-894fff014da0` measures 0.414 m at 1.39 m above its recorded base. Nine
  contributing stations passed holdout fits and the supported arc covered 270°.
- `tree-1b765497454c` measures 0.069 m at 1.30 m above its recorded base, with
  measured section returns from scans 03, 04, and 05.

The diameter records store original inlier scan and cache-row indices. Reopening the
caches reproduced their section and radial support. Endpoint and section marks on the
original photographs are in `outputs/spatial-validation/confirmed-stem-measurement-review.jpg`.
The revised all-tree output is `outputs/spatial-validation/site-001-tree-measurements.csv`.
The Chrome-enabled tests passed, and the live viewer displayed the current values on
all 23 cards after reload without selecting a tree. The browser capture is
`outputs/spatial-validation/expanded-stem-measurements-viewer.png`.

The legacy 4.119 m value was moved to measurement history. Reprojection into scan 00
back showed that the selection included overlapping foliage and ground beside the
path. The old endpoints could not be associated with one tree. The current card now
shows the legacy height as unavailable. There are 17 current height lower bounds.
Five other stems still lack a recoverable local base and show the observed stem span.

## Additional diameter cross-check (2026-12-04)

Reviewed six more hand-traced alternate views and added 3,278 full-resolution E57
source rows to four existing memberships. Each added view retains its original
image, mask, and source rows. The active count remains 23. The scan-02 left fork's
height lower bound increased from 2.116 m to 2.165 m, with both endpoints recoverable
from the original caches.

The additional scan-09 and scan-11 observations of `tree-5e5de10de001` supported
a fifth experimental horizontal trunk diameter of **0.271 m**, measured **1.43 m
above the recorded local base**. Six scans contributed central-section inliers and
four supported station holdouts. The original-image crop and section returns are in
`outputs/spatial-validation/scan-10-slender-trunk-diameter.png`. The all-tree table
includes source scans, measurement status, and the reason a value is unavailable.
The new value is visible before tree selection and after reload in
`outputs/spatial-validation/scan-10-measurements-viewer.png`.

## Remaining limitations

- An operator should review site-wide seam quality and field-check the vertical direction
  and scale. The legacy saved tree is a manually bounded selection with incomplete canopy coverage.
- The historical selection needs an unambiguous stem and local base before measuring height.
- No scientifically applicable individual-tree age-growth model has been verified for Site 001;
  age correctly remains unavailable. The verified FAO plantation table is reference-only.
- The three new scan-00 instances primarily capture visible stem/branch surfaces. Occlusion and the
  single-view mask leave crowns incomplete; they must not be interpreted as complete tree volumes.
  Prop roots, intertwined/co-dominant stems, crown ownership, and sparse high returns still require
  manual add/remove/split/merge review. SAM's predicted mask score is not field accuracy.
- Automatic site-wide segmentation remains deliberately out of scope. The SAM checkpoint is an
  optional local runtime artifact and is not committed to the repository; without it, geometry and
  existing memberships still work while the prompt status reports unavailable.
- Panorama overlays represent supported surface samples, so sparse returns, occlusions, and
  conflicting ownership leave gaps. The depth test has the spatial and depth resolution of its
  grid and cannot detect occluders absent from the scan. Very close stems or imperfectly registered
  returns can still need operator review. The confidence fields characterize measured support
  for the association. Botanical identity still requires field or operator review.

## Species-specific age approximation pass (2026-12-04)

Reopened the live tree store rather than relying on the earlier count. Site 001 currently has 24
active records: 23 full-resolution memberships and one legacy selection. All associated cubemap
and saved overlay evidence was reviewed. Eight stems were conservatively assigned `Avicennia spp.`
at genus level with low qualitative confidence because their selected bases occur directly within
dense fields of slender pencil-like pneumatophores and lack selected-stem stilt roots. Flowers,
fruit, propagules, and uniquely attributable crown leaves are not resolved, so the assignments are
provisional and unverified. Sixteen trees remain unknown.

Added a declarative growth-model registry and safe inverse engine for power, Gompertz, logistic,
monomolecular, and monotonic tabulated relationships. Model definitions validate coefficients,
units, measurement and age domains, geography, environment, stand conditions, protocol, citation,
and source-verification state; equation strings are never executed. Species edits and measurement
updates recalculate persisted age status. The authenticated viewer now exposes an editable species
dropdown, identification state and evidence, measurement quality, explicit age-unavailable reason,
and linked model source when one is applicable. JSON export already includes the enriched records.

The source-verified FAO Can Gio *Rhizophora apiculata* age/mean-DBH table is registered as
reference-only. It represents managed even-aged Vietnamese plantation stand means, not an
individual-tree equation, and cannot be transferred to Site 001. The actual dataset has 18 height
lower bounds, zero complete heights, five experimental horizontal diameters, and zero protocol-valid
DBH values. Consequently zero trees have an applicable model and all 24 numeric ages remain
unavailable: 16 for uncertain identity and eight for missing applicable growth models. The detailed
method and literature decisions are in `docs/spatial/AGE_ESTIMATION_METHODOLOGY.md`; machine-readable
results are in `outputs/spatial-validation/site-001-age-estimation-results.json`.

Verification passed: the default suite completed with 58 tests passed and six opt-in tests skipped;
the four real-Chrome spatial acceptance tests passed separately. The browser run changed a species
in an isolated Site 001 copy, confirmed age-status recalculation and persistence after reload,
restored the assignment, and retained panorama, point-cloud, measurement, highlighting, and error-
state behavior. The screenshot is `outputs/spatial-validation/species-age-viewer.png`. Targeted
Ruff, JavaScript syntax, and `git diff --check` passed.

### Presentation estimates (2026-12-04)

The Site 001 viewer and JSON inventory now show unverified demo ages for 18 trees. Thirteen use
the E57 height lower bound and five additionally use an experimental horizontal trunk section.
Both sizes are compared with a published *Avicennia* plantation growth benchmark. The selected
card shows the measurements, growth assumptions and citation. Six records lack a usable input
after review of their overlays and saved measurements. Scientific ages continue to be
unavailable for Site 001.
