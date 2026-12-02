import json
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = BASE_DIR / "artifacts"
LOGS_DIR = BASE_DIR / "logs"

MODEL_PATH = ARTIFACTS_DIR / "mobilenet_finetuned.keras"
ONNX_MODEL_PATH = ARTIFACTS_DIR / "mobilenet_finetuned.onnx"
METADATA_PATH = ARTIFACTS_DIR / "model_metadata.json"
LOG_FILE_PATH = LOGS_DIR / "app.log"

IMAGE_SIZE = (224, 224)
COST_FN = 500.0
COST_FP = 15.0

LABEL_DEFECT = "DEFECT"
LABEL_OK = "NOT DEFECTED"


def load_best_threshold(metadata_path: Path = METADATA_PATH) -> float:
    if not metadata_path.exists():
        raise FileNotFoundError(f"Metadata file not found at {metadata_path}.")
    return float(json.loads(metadata_path.read_text())["best_threshold"])


THRESHOLD = load_best_threshold()