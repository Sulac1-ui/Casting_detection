import io
import sys
import time
from pathlib import Path

import numpy as np
import tensorflow as tf
from PIL import Image

from src.config import (
    IMAGE_SIZE,
    LABEL_DEFECT,
    LABEL_OK,
    MODEL_PATH,
    load_best_threshold,
)
from src.logger import get_logger

logger = get_logger(__name__)


class CastingDefectPredictor:
    def __init__(self, model_path: Path = MODEL_PATH):
        self.threshold = load_best_threshold()
        logger.info("Loading model from %s", model_path)
        self.model = tf.keras.models.load_model(model_path)

        # Warm up TensorFlow graph once at startup (PIL IMAGE_SIZE is (width, height))
        dummy = np.zeros((1, IMAGE_SIZE[1], IMAGE_SIZE[0], 3), dtype=np.float32)
        _ = self.model(dummy, training=False)

        logger.info("Model loaded & warmed up | threshold=%.4f", self.threshold)

    def _preprocess(self, image: Image.Image) -> np.ndarray:
        # Keep raw [0, 255] pixels — rescaling is already inside the saved model
        img = image.convert("RGB").resize(IMAGE_SIZE)
        arr = np.asarray(img, dtype=np.float32)
        return np.expand_dims(arr, axis=0)

    def predict(self, image: Image.Image) -> dict:
        batch = self._preprocess(image)

        start = time.perf_counter()
        prob = float(self.model(batch, training=False).numpy()[0][0])
        latency_ms = round((time.perf_counter() - start) * 1000, 2)

        label = LABEL_DEFECT if prob >= self.threshold else LABEL_OK
        result = {
            "label": label,
            "probability": round(prob, 4),
            "threshold": round(self.threshold, 4),
            "latency_ms": latency_ms,
        }
        logger.info("Prediction: %s", result)
        return result

    def predict_from_path(self, image_path: str | Path) -> dict:
        with Image.open(image_path) as img:
            return self.predict(img)

    def predict_from_bytes(self, image_bytes: bytes) -> dict:
        with Image.open(io.BytesIO(image_bytes)) as img:
            return self.predict(img)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python src/pipeline/predict.py <path_to_image>")
        sys.exit(1)

    predictor = CastingDefectPredictor()
    print(predictor.predict_from_path(sys.argv[1]))