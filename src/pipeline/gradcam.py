import base64
import io
from pathlib import Path

import numpy as np
import tensorflow as tf
from PIL import Image

from src.config import IMAGE_SIZE


def _jet(heatmap: np.ndarray) -> np.ndarray:
    return (np.stack([np.clip(1.5 - np.abs(4.0 * heatmap - k), 0.0, 1.0) for k in (3.0, 2.0, 1.0)], axis=-1) * 255.0).astype(np.uint8)


def generate_gradcam(model: tf.keras.Model, image: Path | str | Image.Image, alpha: float = 0.4) -> tuple[Image.Image, float]:
    img = (Image.open(image) if isinstance(image, (str, Path)) else image).convert("RGB").resize(IMAGE_SIZE)
    arr = np.asarray(img, dtype=np.float32)
    x = tf.convert_to_tensor(arr[None, ...])

    backbone_idx, backbone = next(
        (i, l) for i, l in enumerate(model.layers)
        if isinstance(l, tf.keras.Model) and not isinstance(l, tf.keras.Sequential)
    )
    conv_layer = next(l.name for l in reversed(backbone.layers) if len(l.output.shape) == 4)
    extractor = tf.keras.Model(backbone.inputs, backbone.get_layer(conv_layer).output)

    for layer in model.layers[1:backbone_idx]:
        x = layer(x, training=False)

    with tf.GradientTape() as tape:
        conv_out = extractor(x, training=False)
        tape.watch(conv_out)
        h = conv_out
        for layer in model.layers[backbone_idx + 1 : -1]:
            h = layer(h, training=False)
        dense = model.layers[-1]
        logit = (tf.matmul(h, dense.kernel) + dense.bias)[:, 0]

    weights = tf.reduce_mean(tape.gradient(logit, conv_out), axis=(0, 1, 2))
    heatmap = tf.reduce_sum(conv_out[0] * weights, axis=-1)
    if tf.reduce_max(heatmap) > 0:
        heatmap = tf.nn.relu(heatmap)
    heatmap = (heatmap - tf.reduce_min(heatmap)) / (tf.reduce_max(heatmap) - tf.reduce_min(heatmap) + 1e-8)

    resized = np.asarray(Image.fromarray((heatmap.numpy() * 255).astype(np.uint8)).resize(IMAGE_SIZE), dtype=np.float32) / 255.0
    blended = ((1.0 - alpha) * arr + alpha * _jet(resized)).clip(0, 255).astype(np.uint8)
    return Image.fromarray(blended), float(tf.nn.sigmoid(logit).numpy()[0])


def image_to_base64(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("utf-8")
