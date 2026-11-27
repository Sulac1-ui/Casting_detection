import os
import json
from pathlib import Path

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = BASE_DIR / "artifacts"
LOGS_DIR = BASE_DIR / "logs"

MODEL_PATH = ARTIFACTS_DIR / "mobilenet_finetuned.keras"
METADATA_PATH = ARTIFACTS_DIR / "model_metadata.json"
LOG_FILE_PATH = LOGS_DIR / "app.log"


# Model & inference settings
IMAGE_SIZE = (224, 224)
# THRESHOLD = float(os.getenv("DEFECT_THRESHOLD", "0.18"))  # Replace 0.18 with your Cell 12 best_threshold

# Business cost matrix (USD)
COST_FN = 500.0
COST_FP = 15.0

# Output labels
LABEL_DEFECT = "DEFECT"
LABEL_OK = "NOT DEFECTED"

def load_best_threshold(metadata_path: Path = METADATA_PATH) -> float:
    if not metadata_path.exists():
        raise FileNotFoundError(
            f"Metadata file not found at {metadata_path}. "
            "Export best_threshold from training first."
        )
    with open(metadata_path, "r") as f:
        data = json.load(f)
    return float(data["best_threshold"])


THRESHOLD = load_best_threshold()