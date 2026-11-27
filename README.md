# Casting Defect Detection API

End-to-end computer vision service for detecting manufacturing defects in metal castings. A fine-tuned **MobileNetV2** classifier is served via **FastAPI** with startup model warm-loading (`lifespan`), a browser-based inspection UI, and automated API tests in `pytest`.

## Highlights

* **Model:** Fine-tuned MobileNetV2 (`artifacts/mobilenet_finetuned.keras`) for binary defect classification (`DEFECT` vs. `NOT DEFECTED`).
* **Decision Threshold:** Tuned to `0.16` to prioritize defect recall on the inspection line.
* **Inference Latency:** ~45–50 ms warm inference on Apple M4 (Metal GPU acceleration) after one-time startup warmup.
* **Production API Patterns:** FastAPI `lifespan` model warm-loading, Pydantic response schemas, MIME/corruption input validation, and structured logging.
* **Automated Testing:** 4-test `pytest` suite covering health checks, valid inference, invalid file types, and corrupted image payloads.

## Project Structure

```text
Casting_Detection/
├── app/
│   └── main.py                 # FastAPI app (UI, /health, /predict, lifespan)
├── artifacts/
│   └── mobilenet_finetuned.keras
├── src/
│   ├── logger.py               # Console + file logging (LOG_TO_FILE toggle)
│   └── pipeline/
│       └── predict.py          # CastingDefectPredictor inference wrapper
├── tests/
│   ├── conftest.py             # Disables file logging during test runs
│   └── test_api.py             # FastAPI TestClient integration tests
├── pyproject.toml
└── requirements.txt
```

## Quickstart

### 1. Clone and Install Dependencies

```bash
git clone <your-repo-url>
cd Casting_Detection
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Start the API Server

```bash
uvicorn app.main:app --reload
```

Once `Application startup complete.` appears:
* **Browser Upload UI:** `http://127.0.0.1:8000/`
* **Interactive Swagger Docs:** `http://127.0.0.1:8000/docs`

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/` | Browser-based image upload UI with instant preview and verdict |
| `GET` | `/health` | Service health status, model load state, and active threshold |
| `POST` | `/predict` | Accepts a JPEG/PNG upload (`file`) and returns defect prediction + latency |

### Example Request (`curl`)

```bash
curl -X POST "[http://127.0.0.1:8000/predict](http://127.0.0.1:8000/predict)" \
  -F "file=@path/to/casting.jpeg"
```

### Example Response

```json
{
  "filename": "cast_def_0_1115.jpeg",
  "label": "DEFECT",
  "probability": 0.9969,
  "threshold": 0.16,
  "latency_ms": 48.2
}
```

## Running Tests

Install test dependencies (`pytest`, `httpx`) if not already installed, then run:

```bash
python -m pytest -v
```

`tests/conftest.py` sets `LOG_TO_FILE=false` so automated test runs do not write synthetic warning entries into `logs/app.log`.

## Roadmap

- [x] Stage 1: Fine-tune MobileNetV2 and export `mobilenet_finetuned.keras`
- [x] Stage 2: Build FastAPI service with `lifespan` warm-loading and upload UI
- [x] Stage 3 (Part 1): Add automated `pytest` API test suite
- [ ] Stage 3 (Part 2): Containerize with a production `Dockerfile` and `HEALTHCHECK`