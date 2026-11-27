import json
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models

from src.config import (
    ARTIFACTS_DIR,
    BASE_DIR,
    COST_FN,
    COST_FP,
    IMAGE_SIZE,
    METADATA_PATH,
    MODEL_PATH,
)
from src.logger import get_logger

logger = get_logger(__name__)
TRAIN_DIR = BASE_DIR / "data" / "train"


def load_data(batch_size: int = 32, seed: int = 42):
    kwargs = dict(
        directory=TRAIN_DIR,
        class_names=["ok_front", "def_front"],  # 0 = OK, 1 = DEFECT
        label_mode="binary",
        image_size=IMAGE_SIZE,
        batch_size=batch_size,
        validation_split=0.2,
        seed=seed,
        shuffle=True,
    )
    train_ds = tf.keras.utils.image_dataset_from_directory(subset="training", **kwargs).prefetch(tf.data.AUTOTUNE)
    val_ds = tf.keras.utils.image_dataset_from_directory(subset="validation", **kwargs).prefetch(tf.data.AUTOTUNE)
    return train_ds, val_ds


def build_model():
    aug = models.Sequential([
        layers.RandomFlip("horizontal_and_vertical"),
        layers.RandomRotation(0.15),
        layers.RandomContrast(0.1),
    ])
    base = tf.keras.applications.MobileNetV2(
        input_shape=(*IMAGE_SIZE, 3), include_top=False, weights="imagenet"
    )
    base.trainable = False

    inputs = layers.Input(shape=(*IMAGE_SIZE, 3))
    x = layers.Rescaling(1.0 / 127.5, offset=-1.0)(aug(inputs))
    x = base(x, training=False)
    x = layers.Dropout(0.3)(layers.GlobalAveragePooling2D()(x))
    outputs = layers.Dense(1, activation="sigmoid")(x)

    return models.Model(inputs, outputs), base


def find_best_threshold(model, val_ds) -> tuple[float, float]:
    y_true, y_prob = [], []
    for imgs, labels in val_ds:
        y_true.append(labels.numpy().ravel())
        y_prob.append(model(imgs, training=False).numpy().ravel())

    y_true, y_prob = np.concatenate(y_true), np.concatenate(y_prob)
    best_t, min_cost = 0.5, float("inf")

    for t in np.linspace(0.05, 0.95, 91):
        preds = (y_prob >= t).astype(int)
        fn = np.sum((y_true == 1) & (preds == 0))
        fp = np.sum((y_true == 0) & (preds == 1))
        cost = fn * COST_FN + fp * COST_FP
        if cost <= min_cost:
            min_cost, best_t = float(cost), round(float(t), 4)

    return best_t, round(min_cost, 2)


def run_training():
    logger.info("Starting training pipeline")
    train_ds, val_ds = load_data()
    model, base = build_model()
    metrics = ["accuracy", tf.keras.metrics.AUC(curve="PR", name="pr_auc")]

    # Stage 1: Train head
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="binary_crossentropy", metrics=metrics)
    model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=10,
        callbacks=[
            tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True)
        ],
    )

    # Stage 2: Fine-tune top 30 layers (keep BatchNorm frozen)
    base.trainable = True
    for layer in base.layers[:-30]:
        layer.trainable = False
    for layer in base.layers:
        if isinstance(layer, layers.BatchNormalization):
            layer.trainable = False

    model.compile(
        optimizer=tf.keras.optimizers.AdamW(1e-5, weight_decay=1e-4),
        loss="binary_crossentropy",
        metrics=metrics,
    )
    model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=15,
        callbacks=[
            tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True),
            tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, min_lr=1e-7),
        ],
    )

    results = model.evaluate(val_ds, verbose=0, return_dict=True)
    best_t, min_cost = find_best_threshold(model, val_ds)

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    model.save(MODEL_PATH)
    METADATA_PATH.write_text(
        json.dumps(
            {
                "model_name": MODEL_PATH.name,
                "best_threshold": best_t,
                "min_val_cost": min_cost,
                "val_accuracy": round(float(results["accuracy"]), 4),
                "val_pr_auc": round(float(results["pr_auc"]), 4),
                "cost_fn": COST_FN,
                "cost_fp": COST_FP,
            },
            indent=2,
        )
    )
    logger.info("Saved model & metadata | threshold=%.4f | val_cost=$%.2f", best_t, min_cost)


if __name__ == "__main__":
    run_training()