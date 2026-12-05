# Mangrove age-estimation methodology

## What the system estimates

MangroScan does not measure biological tree age with LiDAR. It can only infer an approximate age
by inverting a published relationship between age and a structural measurement, after confirming
that the tree taxon, measurement protocol, size range, environment, and stand conditions match the
source study. A structural resemblance is not sufficient evidence of age.

Site 001 currently produces no scientific age values. Its 18
height results are lower bounds, its five numeric diameters are experimental horizontal sections
at recorded elevations rather than DBH, and no locally applicable individual-tree growth equation
has verified coefficients for the eight provisional genus-level identifications.

## Manual terrestrial identification

The existing aerial model was inspected only to recover its supported taxonomy: `Avicennia`,
`Bruguiera`, `Ceriops`, `Nypa fruticans`, `Rhizophora`, and `Sonneratia`. It was not run on E57
cubemaps. Terrestrial records are static operator-editable observations, not model predictions.

Each active tree was reviewed in its original cubemap and saved segmentation overlay. Eight stems
were assigned provisionally to *Avicennia* at genus level with low qualitative confidence. Their
associated images show the selected stems rooted within fields of slender pencil-like
pneumatophores, pale-to-grey bark, and no selected-stem stilt-root system. The imagery does not
resolve diagnostic flowers, fruit, propagules, or crown leaves that can be attributed uniquely to
those stems; *Sonneratia* and other taxa therefore cannot be excluded without field inspection.
The other 16 records remain unknown. No assignment was inferred from height or diameter.

Every record stores the scientific name, common name when used, taxonomic level, identification
method and status, qualitative confidence, visual evidence, source-image references, notes, and
verification status. AI-assisted/manual visual assessments are `provisional` and `unverified`.

## Growth-model registry and inversion

`app/spatial/age.py` validates declarative definitions and implements explicit inverse functions
for power, Gompertz, logistic, monomolecular, and monotonic tabulated relationships. Equation text
is metadata and is never evaluated. Coefficients must be finite and positive; measurement and age
ranges must increase; tabulated values must be strictly monotonic. An inverse solution is rejected
when it is missing, ambiguous, non-finite, or outside the published domain.

The engine distinguishes complete height, height lower bounds, DBH, and horizontal diameter at a
recorded elevation. It performs metres-to-centimetres conversion only for a protocol-matching DBH
model. A lower-bound height is not treated as total height. Current production models do not
authorize an age bound from a height bound.

## Verified literature and applicability decision

The registry contains one source-verified reference relationship:

- FAO, *Management and Utilization of Mangroves in Asia and the Pacific*, Field Document 43
  (1993), Table 7, printed page 20. The table reports stand age, mean main-stem DBH, mean height,
  stocking, and yield for managed *Rhizophora apiculata* plantations in Can Gio, Vietnam. The
  recorded main-stem DBH values are 1.86, 2.44, 3.03, 3.53, 4.59, 5.39, 5.87, 6.33, 6.51, and
  7.45 cm at ages 3, 4, 5, 6, 7, 8, 9, 10, 11, and 15 years. Table 6 reports different annual
  increments among three tidal-inundation soil classes. Source:
  <https://www.fao.org/4/AD559E/ad559e00.pdf#page=26>.

The FAO table is registered as `reference_only_not_individual_tree_age`. Linear interpolation is
implemented only as a reproducible representation of the table, not presented as the publication's
equation. It cannot estimate ages for Site 001 because it describes stand means in an even-aged,
dense, thinned plantation; Site 001 has individual trees in a visually mixed stand, no confirmed
*R. apiculata*, and no protocol-valid DBH.

Two other relevant sources were reviewed but not registered as executable Site 001 models:

- Phan et al. (2019), “Modelling above ground biomass accumulation of mangrove plantations in
  Vietnam,” *Forest Ecology and Management* 432:376–386,
  <https://doi.org/10.1016/j.foreco.2018.09.028>. It models even-aged *R. apiculata* plantations
  aged 4–26 years. The accessible article metadata did not provide a transferable individual-tree
  inverse with all required coefficients and site inputs.
- Agyekum et al. (2026), “Mangrove growth and biomass dynamics along the mud-dominated coast of
  French Guiana,” *Scientific Reports* 16:15869,
  <https://doi.org/10.1038/s41598-026-53756-1>. It fits stand-mean DBH–age curves for
  *Avicennia germinans* and neotropical *Rhizophora* spp. using French Guiana chronosequences.
  These taxa, geography, stand-level protocol, and hydrogeomorphic setting do not match Site 001.

Biomass equations, carbon-stock equations, and height–diameter allometry were excluded because they
do not establish biological age.

## Result statuses and invalidation

Age results carry a nullable value, explicit status and reason, model identifier and citation,
measurement inputs, limitations, validation status, and calculation time. Species edits and new
height or diameter measurements recalculate the result. Membership edits invalidate measurements
and age. The viewer never displays an unavailable value as zero.

## Site 001 result inventory

The generated report is
`outputs/spatial-validation/site-001-age-estimation-results.json`:

- 24 active tree records: 23 full-resolution memberships and one legacy selection.
- 8 provisional genus-level *Avicennia* assignments; 16 unknown.
- 18 height lower bounds; zero complete heights.
- 5 experimental horizontal diameters; zero protocol-valid DBH values.
- Zero applicable individual-tree growth models and zero calculated ages.
- 16 ages unavailable because identification is uncertain; 8 unavailable because no applicable
  model exists for the provisional genus assignment and current measurements.

## Site 001 presentation estimates

The viewer shows an unverified demo age for 18 of the 24 active records, with 13 using a saved
height lower bound and five using both a height lower bound and a supported trunk section.
The demo uses 0.34 m/year for height and 0.95 cm/year for diameter. These rounded averages come
from three *Avicennia* species in 11–16-year-old Bangladesh plantations. The same benchmark is
used for all demo trees, independent of their provisional species assignments.
[Alam and Siddiqi (2012), Table 2](https://bjfsbd.org/wp-content/uploads/2023/08/vol.32-1-article-8-sp.pdf#page=5).

Divide the saved height by 0.34. When the tree has a supported horizontal section, divide its
diameter in centimeters by 0.95. Use the longer implied growth time, rounded to whole years,
so a partial canopy height does not override evidence from a wider trunk. The selected card
shows the component estimates and flags values outside the reference study's ages. The
calculation assumes constant growth and approximates the study's breast-height diameter with
the available section. Local growth can differ, and a short visible canopy can yield a low
height-only estimate. The result does not establish a minimum biological age.

| Tree | Height lower bound | Horizontal section | Demo age |
| --- | ---: | ---: | ---: |
| `tree-5b24950107ce` | 2.165 m | — | ≈6 years |
| `tree-a14e2c5a0fd7` | 3.428 m | 11.9 cm at 2.03 m | ≈13 years |
| `tree-894fff014da0` | 5.682 m | 41.4 cm at 1.39 m | ≈44 years |

Five stems lack a supported local base and the legacy selection contains mixed surfaces.
The demo uses no observed-span substitutes for those six records. Both the viewer and the
JSON export derive `presentation_age` from the current measurements. The published-model
result remains available separately as `age`.

## Field validation required

Future numeric estimates require field-confirmed species, a documented total-height or mangrove-
appropriate DBH protocol, site and stand-condition metadata, and a peer-reviewed relationship with
published coefficients and a matching domain. Locally tagged known-age trees or planting records
are preferred. Prediction intervals must come from the source model or local validation; they must
not be invented from visual confidence or measurement residuals.
