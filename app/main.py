from fastapi import FastAPI, HTTPException, File, UploadFile, Request
from contextlib import asynccontextmanager

from src.pipeline.predict import CastingDefectPredictor
from PIL import UnidentifiedImageError
from pydantic import BaseModel
from src.logger import get_logger
logger = get_logger(__name__)
app = FastAPI(title="Casting Defect API")

from fastapi.responses import HTMLResponse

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

@asynccontextmanager
async def lifespan(app: FastAPI):
    # 1. STARTUP: runs ONCE when Uvicorn starts
    app.state.predictor = CastingDefectPredictor()
    yield  # 2. ACTIVE: server pauses here and handles all /health and /predict requests
    # 3. SHUTDOWN: runs ONCE when you press Ctrl+C to stop Uvicorn

@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Starting FastAPI service and loading model...")
    app.state.predictor = CastingDefectPredictor()
    yield
    logger.info("Shutting down FastAPI service.")


app = FastAPI(
    title="Casting Defect Detection API",
    version="0.1.0",
    lifespan=lifespan,
)

@app.get("/", response_class=HTMLResponse)
# @app.get("/", response_class=HTMLResponse)
def home():
    return """
    <!DOCTYPE html>
    <html>
    <head>
        <title>Casting Defect Inspector</title>
        <style>
            body { font-family: -apple-system, sans-serif; max-width: 480px; margin: 48px auto; padding: 0 16px; text-align: center; }
            .card { border: 1px solid #ddd; border-radius: 12px; padding: 24px; }
            img { max-width: 100%; max-height: 260px; margin: 16px 0; border-radius: 8px; display: none; }
            button { background: #111; color: #fff; border: none; padding: 10px 20px; border-radius: 8px; cursor: pointer; font-size: 15px; }
            #result { margin-top: 18px; padding: 14px; border-radius: 8px; display: none; font-size: 15px; }
            .defect { background: #fee2e2; color: #991b1b; border: 1px solid #fca5a5; }
            .ok { background: #dcfce7; color: #166534; border: 1px solid #86efac; }
        </style>
    </head>
    <body>
        <div class="card">
            <h2>Casting Defect Inspector</h2>
            <input type="file" id="fileInput" accept="image/*" /><br /><br />
            <img id="preview" alt="Uploaded casting preview" />
            <button onclick="checkImage()">Check Casting</button>
            <div id="result"></div>
        </div>

        <script>
            const fileInput = document.getElementById("fileInput");
            const preview = document.getElementById("preview");
            const resultBox = document.getElementById("result");

            fileInput.onchange = () => {
                const file = fileInput.files[0];
                if (file) {
                    preview.src = URL.createObjectURL(file);
                    preview.style.display = "block";
                    resultBox.style.display = "none";
                }
            };

            async function checkImage() {
                const file = fileInput.files[0];
                if (!file) { alert("Select an image first."); return; }

                const formData = new FormData();
                formData.append("file", file);

                const res = await fetch("/predict", { method: "POST", body: formData });
                const data = await res.json();

                if (!res.ok) {
                    resultBox.className = "defect";
                    resultBox.innerHTML = `<strong>Error:</strong> ${data.detail}`;
                } else {
                    const isDefect = data.label === "DEFECT";
                    resultBox.className = isDefect ? "defect" : "ok";
                    resultBox.innerHTML = `
                        <strong>${data.label}</strong><br />
                        Probability: ${(data.probability * 100).toFixed(2)}% (threshold: ${(data.threshold * 100).toFixed(0)}%)<br />
                        Latency: ${data.latency_ms} ms
                    `;
                }
                resultBox.style.display = "block";
            }
        </script>
    </body>
    </html>
    """

@app.get("/health", response_model=HealthResponse)
async def health_check(request: Request) -> HealthResponse:
    predictor: CastingDefectPredictor = request.app.state.predictor
    return HealthResponse(
        status="healthy",
        model_loaded=predictor.model is not None,
        threshold=predictor.threshold,
    )
@app.post("/predict", response_model=PredictionResponse)
async def predict(request: Request, file: UploadFile = File(...)) -> PredictionResponse:
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(
            status_code=400,
            detail=f"Invalid file type: {file.content_type}. Upload a JPEG or PNG image.",
        )

    image_bytes = await file.read()
    if not image_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    try:
        predictor: CastingDefectPredictor = request.app.state.predictor
        result = predictor.predict_from_bytes(image_bytes)
        return PredictionResponse(
            filename=file.filename or "upload",
            **result,
        )
    except UnidentifiedImageError:
        logger.warning("Corrupted or unreadable image uploaded: %s", file.filename)
        raise HTTPException(status_code=400, detail="Could not decode image file.")
    except Exception:
        logger.exception("Unexpected error during /predict for %s", file.filename)
        raise HTTPException(status_code=500, detail="Internal inference error.")


