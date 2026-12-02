import time
import numpy as np
import onnxruntime as ort
import tensorflow as tf

np.object = getattr(np, "object", object)  # NumPy 2.x shim for tf2onnx
import tf2onnx
from src.config import ARTIFACTS_DIR, BASE_DIR, IMAGE_SIZE, MODEL_PATH


def export_onnx(keras_model: tf.keras.Model, onnx_path) -> None:
    """Strip training-only augmentation and export pure inference graph to .onnx."""
    inputs = tf.keras.Input(shape=(*IMAGE_SIZE, 3), name="input_image")
    x = inputs
    for layer in keras_model.layers[1:]:
        if not isinstance(layer, tf.keras.Sequential):
            x = layer(x, training=False)
    inf_model = tf.keras.Model(inputs, x)

    spec = [tf.TensorSpec((None, *IMAGE_SIZE, 3), tf.float32, name="input_image")]

    @tf.function(input_signature=spec)
    def forward(img):
        return {"defect_prob": inf_model(img, training=False)}

    tf2onnx.convert.from_function(forward, input_signature=spec, opset=17, output_path=str(onnx_path))


def avg_ms(fn, runs: int = 20) -> float:
    """Run 1 warmup call, then return average latency in milliseconds."""
    fn()
    t0 = time.perf_counter()
    for _ in range(runs):
        fn()
    return ((time.perf_counter() - t0) / runs) * 1000


if __name__ == "__main__":
    keras_model = tf.keras.models.load_model(MODEL_PATH)
    onnx_path = ARTIFACTS_DIR / "mobilenet_finetuned.onnx"
    export_onnx(keras_model, onnx_path)

    # 1. Parity check on 10 real test images (5 ok + 5 defect)
    paths = sorted((BASE_DIR / "data/test/ok_front").glob("*"))[:5] + sorted(
        (BASE_DIR / "data/test/def_front").glob("*")
    )[:5]
    batch = np.stack(
        [tf.keras.utils.img_to_array(tf.keras.utils.load_img(p, target_size=IMAGE_SIZE)) for p in paths]
    ).astype(np.float32)

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    keras_probs = keras_model(batch, training=False).numpy().ravel()
    onnx_probs = sess.run(["defect_prob"], {"input_image": batch})[0].ravel()
    assert np.allclose(keras_probs, onnx_probs, atol=1e-4), f"Max diff: {np.max(np.abs(keras_probs - onnx_probs))}"

    # 2. Size & single-image speed comparison
    sample = batch[:1]
    k_ms = avg_ms(lambda: keras_model(sample, training=False))
    o_ms = avg_ms(lambda: sess.run(["defect_prob"], {"input_image": sample}))
    k_mb, o_mb = MODEL_PATH.stat().st_size / 1e6, onnx_path.stat().st_size / 1e6

    print(f"Parity max diff : {np.max(np.abs(keras_probs - onnx_probs)):.8f} (PASSED)")
    print(f"Size (MB)       : {k_mb:.2f} -> {o_mb:.2f}")
    print(f"Latency (ms)    : {k_ms:.2f} -> {o_ms:.2f} ({k_ms / o_ms:.2f}x faster)")