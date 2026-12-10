# MangroScan E57 integration handover

Updated 2026-12-11 (Asia/Makassar). The [independent audit](INDEPENDENT_E57_AUDIT.md) records evidence, findings and remaining gates. The active E57 boundary is [current scope](CURRENT_SCOPE.md) and the persisted spatial contract is [data contracts](DATA_CONTRACTS.md).

## Service ownership

- `MangroScan Web` provides mission-linked sensor upload, stage polling, panorama and point-cloud modes, tree inspection and measurement tools.
- `mangroscan-api` authenticates and scopes every dataset operation through the owning flight, mission and organization. The API receives signed byte uploads, finalizes the dataset, and queues `ExecuteSpatialProcessingJob` on `processing`. The worker alone publishes `ready` with its persisted research results. The status route reads PostgreSQL.
- `MangroScan AI Module` runs FastAPI. The worker uploads the verified source to the private spatial service. Extraction, manifests, tree profile data and biomeasurement calculations live in `app/spatial`. The standalone reference viewer is `/spatial?dataset=site-001`.

Antigravity implemented the upload/worker/proxy/viewer integration. The independent audit verified a real browser upload, the asynchronous job, PostgreSQL lineage, preset profile and structured reference parity. Security and correctness revisions require internal authentication for uploaded spatial artifacts, check upload boundaries, prevent duplicate active jobs and premature readiness, verify cache hashes, and withhold unvalidated science from final research fields.

## Reproduce locally

Use a development PostgreSQL/PostGIS database with the repository's application schema and seed identities. Set the API's `SPATIAL_SERVICE_URL` and `SPATIAL_SERVICE_API_KEY` to the loopback AI service and its configured key. FastAPI uses `API_KEYS`; never set these values in Web variables. Keep off-host access to the internal service restricted and allow only approved reference dataset IDs through `SPATIAL_PUBLIC_DATASET_IDS`. Set the Web `VITE_API_BASE_URL` to the local Laravel `/api/v1` base. Use the same hostname consistently for the Web app and its configured CORS origins.

Run the commands in separate terminals from the indicated repository:

```powershell
# MangroScan AI Module
python -m pip install -r requirements-spatial.txt
python -m uvicorn app.main:app --host 127.0.0.1 --port 8001

# mangroscan-api, with its local database configured
php artisan migrate
php artisan serve --host=127.0.0.1 --port=8000

# mangroscan-api, separate queue worker
php artisan queue:work database --queue=processing,exports,reports,default --sleep=2 --tries=1 --timeout=1800

# MangroScan Web
npm run dev -- --host 127.0.0.1 --port 5173
```

The single-threaded PHP development server worked for the measured browser upload. The final Chrome verification used loopback Apache with the Laravel environment inherited by the service process so concurrent asset requests remained responsive. For deployment, apply the API's DCL scripts (including `062_spatial_result_write_grants.sql`), then validate reverse-proxy `PUT` body size, private storage, worker timeout, queue reservation and disk headroom. The upload form uses 16 MiB chunks and Laravel accepts at most 32 MiB per chunk. The audited path uses local private storage. S3/R2 multipart and multi-node shared storage were not verified.

1. Sign in with an operator authorized to upload to an active development mission. The seeded researcher used for reference reads has no `media.upload` permission. Select the operator uploads directory or start from the mission/flight workspace.
2. Choose **Upload E57 / LiDAR**, mission `MSN-222`, eligible flight `SRT-222`, and the Realsee Galois LiDAR scanner. Select `datasets/realsee/site-001/point_cloud.e57` from the AI checkout. The input should identify as `lidar_point_cloud`. Keep the original file unchanged.
3. Wait for finalization and track the dataset by its own ID. Confirm a queued job on `processing`, followed by worker-driven stages. If the row stalls at `queued`, check whether the worker is listening to that queue. If it fails, inspect server-side logs for the job ID and retry using the dataset's process action after resolving the cause.
4. Open the dataset in the spatial viewer. Match `14` scenes, `5,673,634` source points, `472,803` preview points, and `24` active trees. For the fingerprint-matched profile, check the disclosures and compare the dataset-scoped `analysis`, scene inventories, and asset bytes with `site-001`. The two dataset IDs should be different.
5. Read the manifest's `extraction_identity`, `extraction_parameter_fingerprint`, `extraction_artifact_sha256`, and `cache_reused` fields on a current extraction. Older ready records remain readable. Their next processing run regenerates extraction evidence before it can reuse the cache.

## Regression commands

```powershell
# AI Module
python -m pytest -ra
$env:SPATIAL_BROWSER_ACCEPTANCE = '1'
python -m pytest -q tests/test_spatial_browser.py tests/test_spatial_association.py

# API
php artisan test --compact
php artisan test --compact tests/Feature/Sensor/SpatialE57ProcessingIntegrationTest.php
# Dedicated, disposable PostgreSQL test database only
php vendor/bin/phpunit -c phpunit.pgsql.xml

# Web
npm run build
npm run lint
npm run test:media
npm run test:api-client
npm run test:role-routing
npm run test:cutover
npm test
```

Provision the PostgreSQL test database as specified in the API repository's `docs/PostgreSQL_Testing.md`. Point `phpunit.pgsql.xml` only at its isolated database. Run the opt-in AI browser suite with reference outputs and an installed Chrome. An isolated `--basetemp` directory per concurrent pytest run keeps test fixtures independent.

## Boundaries for the next change

Only the exact Site 001 SHA-256 and size activate its predefined segments. Generic E57 files can expose their decoded points and available embedded panoramas. Site 001 carries height lower bounds, experimental trunk sections, provisional manual species and illustrative ages. It carries no georeferenced tree points or production individual age estimates. The aerial YOLO26 model is outside this terrestrial pipeline. Keep derived artifacts and scientific provenance tied to their source and dataset. Changes to segmentation, metric/growth models, or georeferencing require representative-data validation and explicit scope review.

SDS-05 and SDS-06 are unimplemented. The standalone workbench has additional authoring operations. The dedicated PostgreSQL suite, report editor browser test and production topology are tracked separately in the audit. Do not delete old caches or audit data as part of routine setup.
