# Spatial implementation plan

## Completed P0 foundation

1. Direct low-level E57 validation and original JPEG blob extraction.
2. Per-scan pose application, full-resolution cache, and sampled binary PLY generation.
3. Panorama and point-cloud viewer integrated into FastAPI at `/spatial`.
4. Authenticated background registration, status, tree CRUD, measurement, species, age-safeguard,
   and export endpoints.
5. One real manually bounded tree with a lower-bound height and rejected unsupported diameter.

## Next P0 validation

1. Operator seam/roll review of all 14 panoramas in the deployed browser.
2. Field/plumb confirmation of Z direction and one known metric distance.
3. Refine the real tree selection in the point-cloud UI and manually verify base/top endpoints.

Browser rendering has been exercised against Site 001 with Playwright. Pannellum and Three.js
are served locally. See `PROGRESS.md` for acceptance results and screenshots.

## P1

Add stem candidate proposals, selection add/remove/merge/split operations, SAM 2 only if resource
budgets allow, calibrated mask projection with visibility checks, better cross-scan association,
and vetted growth-model records. P2 remains deferred per `CURRENT_SCOPE.md`.
