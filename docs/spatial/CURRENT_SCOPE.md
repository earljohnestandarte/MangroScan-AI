# Current spatial scope

This file is authoritative for MangroScan spatial work.

## Active objective

Load a Realsee ASTM E57 file directly, extract its original cubemap JPEGs, transform scan-local
points into one metric frame exactly once, and let an operator view, select, persist, and measure
real mangrove tree instances. The mandatory path is E57 ingestion, panorama and point-cloud
delivery, assisted/manual tree segmentation, tree highlighting, and defensible height output.

The source E57 and full-resolution per-scan caches are measurement sources. The sampled binary
PLY is visualization-only. Camera and scan quaternions use `w,x,y,z`. Vertical axis and sign must
come from scanner trajectory and verified up-camera poses, not from an assumed positive Z.

## Scientific rules

- A local tree base is required; the site-wide minimum is not a tree base.
- Incomplete canopy produces a lower bound or unavailable result.
- Diameter is named for its actual measurement height. It is not DBH unless protocol conditions
  have been checked. Failed circular fits remain unavailable.
- Terrestrial species is manual/field-derived unless a terrestrial method is validated. The
  existing aerial model remains unchanged and is not silently reused.
- Age is unavailable unless a cited species/site model with verified coefficients, units, range,
  geography, environment, validation, and limitations has been registered. Biomass equations are
  not age equations.

## Explicitly out of active scope

COLMAP, OpenMVS, Structure from Motion, Multi-View Stereo, DNG-based 3D reconstruction,
monocular depth as the primary measurement method, Gaussian Splatting, and training new deep
learning models. Existing DNG decoding code/tests remain supported as legacy functionality.

## Priority

P0 is the working operator-assisted path on actual E57 data. SAM-assisted masks, improved stem
candidates, and cross-view projection are P1. Automatic site-wide segmentation, advanced
cross-scan tracking, crown volume, and model training are deferred.

## Species and age implementation

Terrestrial species assignments are persistent, editable manual records using the existing
genus-level taxonomy. They retain evidence, image references, qualitative confidence, and
verification state. Age evaluation is dynamic and provenance-bearing, but remains unavailable
unless an approved individual-tree model matches the taxon, structural measurement protocol,
range, geography, environment, and stand conditions. Source-verified literature that does not meet
those conditions may be retained as a reference-only model and must not produce a tree age. See
`docs/spatial/AGE_ESTIMATION_METHODOLOGY.md`.

For the Site 001 presentation, the viewer and JSON inventory may include a separate
`presentation_age` field labeled unverified. It uses available E57 height lower bounds and
experimental trunk sections under documented reference growth assumptions. The scientific
`age` field continues to require an applicable individual-tree model.
