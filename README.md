# Casting Defect Detection API

End-to-end computer vision service for detecting manufacturing defects in metal castings. A fine-tuned **MobileNetV2** classifier (`artifacts/mobilenet_finetuned.keras`) is served via **FastAPI** with startup model warm-loading (`lifespan`), a static black-box QA portal (`app/static/`), and automated API tests in `pytest`.

## Highlights

* **Model:** Fine-tuned MobileNetV2 (`artifacts/mobilenet_finetuned.keras`) for binary defect classification (`DEFECT` vs. `NOT DEFECTED`).
* **Decision Threshold:** Tuned to `0.16` (`load_best_threshold()` in `src/config.py`) to prioritize defect recall on the inspection line.
* **Inference & Warmup:** Loads once at startup via FastAPI `lifespan` and runs a startup warmup pass in `CastingDefectPredictor` (`src/pipeline/predict.py`) to eliminate first-request graph-tracing overhead (~75–280 ms warm inference on Apple M4).
* **Static QA Portal & API (`app/main.py`, `app/static/`):** Serves the static QA portal (`index.html`, `styles.css`, `app.js`) alongside `/health` and `/predict`, with Pydantic response schemas, MIME/corruption input validation, and structured logging.
* **Automated Testing:** 4-test `pytest` suite (`tests/test_api.py`) covering health checks, valid image inference, invalid file types, and corrupted image payloads.

## Project Structure

```text
Casting_Detection/
├── app/
│   ├── main.py                  # FastAPI lifespan, routes, and static file mounting
│   └── static/
│       ├── index.html           # Black-box QA portal UI
│       ├── styles.css           # QA portal styling
│       └── app.js               # Client-side upload, threshold view, and JSON inspector
├── artifacts/
│   ├── mobilenet_finetuned.keras
│   └── model_metadata.json
├── src/
│   ├── config.py                # Model path, IMAGE_SIZE, labels, threshold loader
│   ├── logger.py                # Console + file logging (LOG_TO_FILE toggle)
│   └── pipeline/
│       └── predict.py           # CastingDefectPredictor inference wrapper with warmup
├── tests/
│   ├── conftest.py              # Disables file logging during test runs
│   └── test_api.py              # FastAPI TestClient integration tests
├── pyproject.toml
└── requirements.txt
```

## Quickstart

### 1. Clone and Install Dependencies

```bash
git clone https://github.com/Sulac1-ui/Casting_detection.git
cd Casting_detection
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Start the API Server

```bash
uvicorn app.main:app --reload
```

Once `Application startup complete.` appears:

* **QA Portal UI:** `http://127.0.0.1:8000/`
* **Interactive Swagger Docs:** `http://127.0.0.1:8000/docs`

## API Endpoints

| Method | Endpoint   | Description                                                              |
|--------|------------|--------------------------------------------------------------------------|
| `GET`  | `/`        | Serves the static QA portal UI (`app/static/index.html`)                 |
| `GET`  | `/health`  | Service health status, model load state, and active threshold            |
| `POST` | `/predict` | Accepts an image upload (`file`) and returns defect prediction + latency |

### Example Request (`curl`)

```bash
curl -X POST "http://127.0.0.1:8000/predict" \
  -F "file=@path/to/casting.jpeg"
```

### Example Response

```json
{
  "filename": "cast_def_0_1115.jpeg",
  "label": "DEFECT",
  "probability": 0.9969,
  "threshold": 0.16,
  "latency_ms": 75.75
}
```

## Running Tests

Install test dependencies (`pytest`, `httpx`) if not already installed, then run:

```bash
python -m pytest -v
```

`tests/conftest.py` sets `LOG_TO_FILE=false` so automated test runs do not write synthetic warning entries into `logs/app.log`.

## Deployment (Render)

* **Start Command:** `uvicorn app.main:app --host 0.0.0.0 --port $PORT`
* **Startup Warmup:** `CastingDefectPredictor.__init__` runs a dummy forward pass on load so initial requests do not pay graph-tracing overhead on Render instances.

## Roadmap

- [x] Stage 1: Fine-tune MobileNetV2 and export `mobilenet_finetuned.keras`
- [x] Stage 2: Build FastAPI service with `lifespan` warm-loading and static QA portal (`app/static/`)
- [x] Stage 3: Add automated `pytest` API test suite (`tests/test_api.py`)
- [x] Stage 4: Deploy to Render with startup warmup