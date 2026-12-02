from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import UnidentifiedImageError
from pydantic import BaseModel

from src.config import THRESHOLD
from src.logger import get_logger
from src.pipeline.predict import CastingDefectPredictor

logger = get_logger(__name__)
STATIC_DIR = Path(__file__).resolve().parent / "static"


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    threshold: float


class PredictionResponse(BaseModel):
    filename: str
    label: str
    probability: float
    threshold: float
    latency_ms: float
    gradcam_base64: str | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.predictor = CastingDefectPredictor()
    yield


app = FastAPI(title="Casting Defect Detection API", version="0.1.0", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/", include_in_schema=False)
async def homepage():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/health", response_model=HealthResponse)
async def health_check(request: Request) -> HealthResponse:
    p: CastingDefectPredictor = request.app.state.predictor
    return HealthResponse(status="healthy", model_loaded=p.session is not None, threshold=p.threshold)


@app.post("/predict", response_model=PredictionResponse)
async def predict(
    request: Request,
    file: UploadFile = File(...),
    threshold: float = Form(THRESHOLD),
) -> PredictionResponse:
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail=f"Invalid file type: {file.content_type}. Upload a JPEG or PNG image.")

    image_bytes = await file.read()
    if not image_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    try:
        p: CastingDefectPredictor = request.app.state.predictor
        result = p.predict_from_bytes(image_bytes, threshold=threshold)
        return PredictionResponse(filename=file.filename or "upload", **result)
    except UnidentifiedImageError:
        raise HTTPException(status_code=400, detail="Could not decode image file.")
    except Exception:
        logger.exception("Unexpected error during /predict for %s", file.filename)
        raise HTTPException(status_code=500, detail="Internal inference error.")
