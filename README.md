# MangroScan Inference API

Production-oriented FastAPI service that runs mangrove canopy instance segmentation, bounding-box localization, and multi-class species analysis (bundled with `models/yolo26_mangrove_seg.pt` Ultralytics YOLO26-Seg checkpoint) with optional secondary species classification. Models are loaded and warmed once during application startup; request processing reuses the loaded model and runtime sessions.

## Features

- Streaming, size-limited JPG/PNG/TIFF and MP4/MOV/AVI uploads
- Private signed-URL ingestion for large Supabase media without proxying file bodies through tunnels
- API-key authentication with constant-time comparison and key rotation support
- YOLO letterbox preprocessing, confidence filtering, class-aware NMS, and coordinate scaling
- Standalone tree detection & counting or two-stage pipeline with species classification
- Annotated image/video outputs and append-only JSONL inference records
- Structured logs and request IDs, readiness reporting, graceful model/media errors
- Swagger UI at `/docs`, ReDoc at `/redoc`, and container packaging

## Run locally

Python 3.11 or newer is required.

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
# Replace API_KEYS in .env before starting.
uvicorn main:app --host 0.0.0.0 --port 8000
```

The service defaults to loading `models/yolo26_mangrove_seg.pt` as the primary YOLO26 instance segmentation and species detection model (`Avicennia`, `Bruguiera`, `Ceriops`, `Mangrove crown`, `Nypa fruticans`, `Rhizophora`, `Sonneratia`, and non-mangrove exclusion classes read dynamically from `model.names`). If a secondary species classification checkpoint (`CLASSIFICATION_MODEL_PATH`) is not provided, the service uses the integrated multi-class segmentation predictions directly:
- `POST /api/v1/detection/image` and `POST /api/v1/detection/video` detect, count, and annotate trees.
- `POST /api/v1/analyze/image` and `POST /api/v1/analyze/video` return full detection counts, coordinates, and bounding box summaries labeled with the detected canopy class.
- `POST /api/v1/classification/...` endpoints cleanly report 503 if species classification is not configured.

## API

The browser-friendly integration guide is available at `http://localhost:8000/guide` (and is the
default landing page). Swagger UI remains available at `/docs` and ReDoc at `/redoc`.

Health and model metadata:

```powershell
Invoke-RestMethod http://localhost:8000/api/v1/health
Invoke-RestMethod http://localhost:8000/api/v1/models
```

Independent detection:

```bash
curl -X POST http://localhost:8000/api/v1/detection/image \
  -H "X-API-Key: replace-with-a-long-random-key" \
  -F "file=@mangroves.jpg"
```

Direct classification of a cropped, single-tree image:

```bash
curl -X POST http://localhost:8000/api/v1/classification/image \
  -H "X-API-Key: replace-with-a-long-random-key" \
  -F "file=@single-tree.jpg"
```

Combined detection and species analysis:

```bash
curl -X POST http://localhost:8000/api/v1/analyze/video \
  -H "X-API-Key: replace-with-a-long-random-key" \
  -F "file=@mangroves.mp4"
```

Each capability has separate image and video routes under `/api/v1/detection/`,
`/api/v1/classification/`, and `/api/v1/analyze/`. Direct classification applies the model to
the entire image or sampled full video frame and therefore expects one isolated tree. The legacy
`/predict/image` and `/predict/video` routes remain as deprecated aliases for combined analysis.

The trusted MangroScan Edge Function uses `POST /api/v1/source` with a 15-minute signed
`media-assets` URL. FastAPI validates the HTTPS Supabase host/path and streams the object into its
size-limited temporary directory. This avoids the 16 MB HTTP request-body limit imposed by
Microsoft Dev Tunnels while keeping the Storage bucket private.

## Architecture

The HTTP layer only authenticates, validates and streams uploads before calling a service:

```text
app/api/v1/detection.py       -> DetectionService
app/api/v1/classification.py  -> ClassificationService
app/api/v1/analysis.py        -> InferencePipeline

InferencePipeline
  -> DetectionService.detect()
  -> crop detected regions
  -> ClassificationService.classify()
  -> annotations and aggregate response
```

`VideoReader` and `AnnotatedVideo` own reusable streaming video I/O, while
`InferenceRecorder` provides one audit convention for all capabilities. The model adapters remain
the only components that call ONNX Runtime and Ultralytics/PyTorch, so adding future pipelines does
not duplicate model preprocessing or inference.

Output media is exposed under the unguessable returned paths in `/outputs/images/` and
`/outputs/videos/`. Audit metadata is never exposed as static content and is written to
`outputs/logs/inference-results.jsonl`.

Video detection and analysis return `unique_tree_count` and its compatibility alias `trees_detected`.
Both represent estimated unique trees within the uploaded video. `trees` contains one record per
accepted canonical identity. `per_frame_statistics` and `post_nms_detection_count` describe frame
detections for diagnostics. Video classification continues to return predictions per sampled frame.
See [video tracking architecture, settings, and benchmark](docs/VIDEO_TRACKING.md).
Set `VIDEO_FRAME_INTERVAL` above 1 to sample inference frames. Annotated delivery videos are capped
by `VIDEO_OUTPUT_MAX_WIDTH` and `VIDEO_OUTPUT_MAX_FPS` so they remain practical to persist and view;
inference coordinates and statistics continue to use the original source frames.

## Important configuration

All settings in `.env.example` can be supplied as environment variables. `API_KEYS` is a
comma-separated list; an empty value fails closed and makes both prediction routes return 401.
For GPU inference set a compatible ONNX provider (for example `CUDAExecutionProvider`), install
the corresponding runtime package, and set `TORCH_DEVICE=cuda:0`.

Do not run multiple Uvicorn workers against a GPU unless memory has been sized for one model copy
per worker. For horizontal scaling, use one worker per container and place object storage or a
database-backed `ResultStore` behind the service.

The supplied model metadata identifies Ultralytics and an AGPL-3.0 license. Confirm that your
deployment and any commercial distribution comply with the applicable model/tooling license.

## Container

```bash
docker build -t mangroscan-api .
docker run --rm -p 8000:8000 \
  -e API_KEYS=replace-with-a-long-random-key \
  -v mangroscan-outputs:/service/outputs \
  mangroscan-api
```

## Tests

```powershell
python -m pip install -r requirements-dev.txt
pytest
ruff check .
```

## E57 spatial intelligence

Install the spatial dependencies and ingest the actual Realsee export once:

```powershell
python -m pip install -r requirements-spatial.txt
python -m app.spatial.e57 datasets/realsee/site-001/point_cloud.e57 outputs/spatial/site-001
uvicorn main:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000/spatial?dataset=site-001` for synchronized dataset access to the
panorama and point-cloud views. Mutating tree operations require the existing `X-API-Key` value.
The original E57/full-resolution scan caches are used for measurements; the binary PLY is only a
sampled display asset. See `docs/spatial/CURRENT_SCOPE.md` for the authoritative scope and
scientific safeguards.
