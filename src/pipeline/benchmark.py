"""
Benchmarking script for the casting detection model. Now we are creating a script to benchmark the model on the test dataset. 
The script will load the test dataset, make predictions using the trained model, and compute various performance metrics such as accuracy, precision, recall, and F1 score. The results will be saved to a JSON file for further analysis.
Also , we will compute the confusion matrix and save it as a CSV file for visualization purposes.
and Elasticnet and mobilenet are used for transfer learning and fine-tuning the model. 
The script will also include a function to load the model from the specified path and make predictions on the test dataset. 
The performance metrics will be computed using scikit-learn's built-in functions, and the results will be printed to the console for quick reference.
"""

import json
import os 
import time 
from pathlib import Path
import numpy as np
import tensorflow as tf
from sklearn.metrics import average_precision_score, precision_score, recall_score, confusion_matrix
from src.config import ARTIFACTS_DIR, BASE_DIR, COST_FN, COST_FP, IMAGE_SIZE, MODEL_PATH


DATA_DIR = BASE_DIR / "data"
BATCH_SIZE = 32
SEED = 42

def load_splits():
    """Load train, val, and test datasets with ok_front=0 and def_front=1."""
    common_args = {
        "image_size": IMAGE_SIZE,
        "batch_size": BATCH_SIZE,
        "label_mode": "binary",
        "class_names": ["ok_front", "def_front"],
    }

    train_ds = tf.keras.utils.image_dataset_from_directory(
        DATA_DIR / "train", seed=SEED, **common_args
    )
    val_ds = tf.keras.utils.image_dataset_from_directory(
        DATA_DIR / "val", shuffle=False, **common_args
    )
    test_ds = tf.keras.utils.image_dataset_from_directory(
        DATA_DIR / "test", shuffle=False, **common_args
    )

    autotune = tf.data.AUTOTUNE
    train_ds = train_ds.cache().shuffle(1000, seed=SEED).prefetch(autotune)
    val_ds = val_ds.cache().prefetch(autotune)
    test_ds = test_ds.cache().prefetch(autotune)

    return train_ds, val_ds, test_ds


def build_backbone_model(backbone_name: str= 'efficientnetb0'):
    """Build a frozen transfer-learning classifier expecting [0, 255] RGB images."""
    inputs = tf.keras.Input(shape=(*IMAGE_SIZE, 3))

    x= tf.keras.layers.RandomFlip("horizontal")(inputs)
    x= tf.keras.layers.RandomContrast(0.3)(x)

    if backbone_name == 'efficientnetb0':
        base= tf.keras.applications.EfficientNetB0(
            include_top=False, weights="imagenet", input_shape=(*IMAGE_SIZE, 3)
        )
    else:
        raise ValueError(f"Unsupported backbone: {backbone_name}")

    base.trainable = False
    x = base(x, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.2)(x)
    outputs = tf.keras.layers.Dense(1, activation="sigmoid")(x)

    model= tf.keras.Model(inputs, outputs, name=f"{backbone_name}_casting_detection_model")

    return model, base

def train_two_stages(
        backbone_name: str,
        train_ds: tf.data.Dataset,
        val_ds: tf.data.Dataset,   
        epoch_head: int= 6,
        epoch_finetune: int= 6,
        learning_rate_head: float= 1e-3,
        ):
    """Train the model in two stages: head training and fine-tuning."""
    model, base = build_backbone_model(backbone_name)

    # Stage 1: Train the head/ Frozen base
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate_head),
        loss=tf.keras.losses.BinaryCrossentropy(),
        metrics=[tf.keras.metrics.AUC(curve="PR", name="pr_auc")],
        )
    model.fit(train_ds, validation_data=val_ds, epochs=epoch_head, verbose=1)

    # Stage 2: Unfreeze top 30 layers while keeping BatchNormalization frozen
    base.trainable = True
    for layer in base.layers[:-30]:
        layer.trainable = False
    for layer in base.layers[-30:]:
        if isinstance(layer, tf.keras.layers.BatchNormalization):
            layer.trainable = False

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
        loss="binary_crossentropy",
        metrics=[tf.keras.metrics.AUC(curve="PR", name="pr_auc")],
    )
    early_stop = tf.keras.callbacks.EarlyStopping(
        monitor="val_pr_auc",
        mode="max",
        patience=3,
        restore_best_weights=True,
    )
    model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epoch_finetune,
        callbacks=[early_stop],
        verbose=1,
    )

    save_path = ARTIFACTS_DIR / f"{backbone_name}_finetuned.keras"
    model.save(save_path)
    return model, save_path

def find_best_threshold(y_true: np.ndarray, y_prob: np.ndarray)->tuple[float, float]:
    """Sweep thresholds on validation probabilities to minimize FN*$500 + FP*$15."""
    y_true = np.asarray(y_true).ravel()
    y_prob = np.asarray(y_prob).ravel()
    best_t= 0.5 
    min_cost= float("inf")


    for t in np.arange(0.05, 0.96, 0.01):
        preds = (y_prob >= t).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_true, preds).ravel()
        cost = COST_FN * fn + COST_FP * fp
        if cost < min_cost:
            min_cost = float(cost)
            best_t = np.round(float(t), 2)
    return best_t, min_cost

def evaluate_model(
        model: tf.keras.Model, 
        model_path: Path,
        test_ds: tf.data.Dataset, 
        val_ds: tf.data.Dataset,
        )-> dict:
    """Evaluate the model on the test dataset and compute performance metrics."""
    # Lock optimal threshold based on validation set
    y_val = np.concatenate([y.numpy().ravel() for _, y in val_ds])
    val_prob = model.predict(val_ds, verbose=0).ravel()
    best_t, min_val_cost = find_best_threshold(y_val, val_prob)


    #Evaluate on test set with frozen threshold
    y_test = np.concatenate([y.numpy().ravel() for _, y in test_ds])
    test_prob = model.predict(test_ds, verbose=0).ravel()
    test_preds = (test_prob >= best_t).astype(int)

    tn, fp, fn, tp= confusion_matrix(y_test, test_preds, labels=[0, 1]).ravel()
    test_cost = COST_FN * fn + COST_FP * fp

    # Single image latency benchmark 1 warmup + 20 runs 
    # sample = next(iter(test_ds.unbatch().batch(1)))
    sample= next(iter(test_ds))[0][:1]
    _= model.predict(sample, verbose=0)  # warmup
    t0= time.perf_counter()
    for _ in range(20):
        _= model.predict(sample, verbose=0)
    latency= (time.perf_counter() - t0) / 20 *1000  # ms

    return {
        "model_name": model_path.name,
        "best_threshold": best_t,
        "min_val_cost": min_val_cost,
        "test_cost": test_cost,
        "test_fn": int(fn),
        "test_fp": int(fp),
        "test_pr_auc": round(float(average_precision_score(y_test, test_prob)), 4),
        "test_defect_recall": round(
            float(recall_score(y_test, test_preds, zero_division=0)), 4
        ),
        "test_defect_precision": round(
            float(precision_score(y_test, test_preds, zero_division=0)), 4
        ),
        "size_mb": round(model_path.stat().st_size / (1024 * 1024), 2),
        "latency_ms": round(latency, 2),
    }

if __name__ == "__main__":
    train_ds, val_ds, test_ds = load_splits()
    results = []

    # 1. Benchmark existing MobileNetV2 baseline
    if MODEL_PATH.exists():
        mobilenet = tf.keras.models.load_model(MODEL_PATH)
        results.append(evaluate_model(mobilenet, MODEL_PATH, val_ds, test_ds))

    # 2. Load or train EfficientNetB0, then benchmark
    effnet_path = ARTIFACTS_DIR / "efficientnetb0_finetuned.keras"
    if effnet_path.exists():
        effnet = tf.keras.models.load_model(effnet_path)
    else:
        effnet, effnet_path = train_two_stages("efficientnetb0", train_ds, val_ds)
    results.append(evaluate_model(effnet, effnet_path, val_ds, test_ds))

    out_path = ARTIFACTS_DIR / "benchmark_results.json"
    out_path.write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))



















"""if __name__ == "__main__":
    train_ds, val_ds, _ = load_splits()
    save_path = ARTIFACTS_DIR / "efficientnetb0_finetuned.keras"

    if save_path.exists():
        model = tf.keras.models.load_model(save_path)
    else:
        model, save_path = train_two_stages("efficientnetb0", train_ds, val_ds)

    y_val = np.concatenate([y.numpy().ravel() for _, y in val_ds])
    val_prob = model.predict(val_ds, verbose=0).ravel()
    best_t, min_val_cost = find_best_threshold(y_val, val_prob)

    print(f"Best validation threshold: {best_t}")
    print(f"Minimum validation cost: ${min_val_cost:.2f}")"""












# if __name__ == "__main__":
#     train_ds, val_ds, test_ds = load_splits()
#     images, labels = next(iter(train_ds))
#     print("Batch image shape:", images.shape)
#     print("Batch label shape:", labels.shape)
#     print("Sample labels (0=ok, 1=def):", labels[:10].numpy().ravel())


# if __name__ == "__main__":
#     train_ds, val_ds, test_ds = load_splits()
#     # model, base = build_backbone_model("efficientnetb0")
#     model, save_path = train_two_stages("efficientnetb0", train_ds, val_ds)

#     images, _ = next(iter(train_ds))
#     preds = model(images, training=False)

#     trainable_params = sum(tf.keras.backend.count_params(w) for w in model.trainable_weights)
#     total_params = model.count_params()

#     print("Model name:", model.name)
#     print("Prediction batch shape:", preds.shape)
#     print("Sample raw probabilities:", preds[:5].numpy().ravel())
#     print(f"Trainable params: {trainable_params:,} / Total params: {total_params:,}")
#     print("Saved fine-tuned model to:", save_path)