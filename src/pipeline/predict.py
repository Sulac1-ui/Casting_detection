import io
import sys
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image

from src.config import IMAGE_SIZE, LABEL_DEFECT, LABEL_OK, MODEL_PATH, ONNX_MODEL_PATH, load_best_threshold
from src.logger import get_logger

logger = get_logger(__name__)


class CastingDefectPredictor:
    def __init__(self, model_path: Path = ONNX_MODEL_PATH):
        self.threshold = load_best_threshold()
        self._keras_model = None
        self.session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
        self.session.run(["defect_prob"], {"input_image": np.zeros((1, IMAGE_SIZE[1], IMAGE_SIZE[0], 3), dtype=np.float32)})
        logger.info("ONNX model loaded & warmed up | threshold=%.4f", self.threshold)

    def _preprocess(self, image: Image.Image) -> np.ndarray:
        return np.asarray(image.convert("RGB").resize(IMAGE_SIZE), dtype=np.float32)[None, ...]

    def _gradcam_b64(self, image: Image.Image) -> str:
        import tensorflow as tf
        from src.pipeline.gradcam import generate_gradcam, image_to_base64

        self._keras_model = self._keras_model or tf.keras.models.load_model(MODEL_PATH)
        overlay, _ = generate_gradcam(self._keras_model, image)
        return image_to_base64(overlay)

    def predict(self, image: Image.Image, threshold: float | None = None, include_gradcam: bool = True) -> dict:
        thresh = self.threshold if threshold is None else threshold
        start = time.perf_counter()
        prob = float(self.session.run(["defect_prob"], {"input_image": self._preprocess(image)})[0][0][0])
        latency_ms = round((time.perf_counter() - start) * 1000, 2)

        is_defect = prob >= thresh
        result = {
            "label": LABEL_DEFECT if is_defect else LABEL_OK,
            "probability": round(prob, 4),
            "threshold": round(thresh, 4),
            "latency_ms": latency_ms,
            "gradcam_base64": self._gradcam_b64(image) if (is_defect and include_gradcam) else None,
        }
        logger.info("Prediction: %s", {k: v for k, v in result.items() if k != "gradcam_base64"})
        return result

    def predict_from_path(self, image_path: str | Path, threshold: float | None = None, include_gradcam: bool = True) -> dict:
        with Image.open(image_path) as img:
            return self.predict(img, threshold=threshold, include_gradcam=include_gradcam)

    def predict_from_bytes(self, image_bytes: bytes, threshold: float | None = None, include_gradcam: bool = True) -> dict:
        with Image.open(io.BytesIO(image_bytes)) as img:
            return self.predict(img, threshold=threshold, include_gradcam=include_gradcam)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("Usage: python -m src.pipeline.predict <path_to_image>")
    res = CastingDefectPredictor().predict_from_path(sys.argv[1])
    print({k: (f"<{len(v)} chars>" if k == "gradcam_base64" and v else v) for k, v in res.items()})
