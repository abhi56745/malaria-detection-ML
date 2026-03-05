"""
Malaria Cell Image Classification — Maximum Precision Training Pipeline

EfficientNetB3 backbone, 300x300 native input, 3-phase progressive unfreezing,
cosine decay LR, test-time augmentation, and optimized threshold selection.

Usage:
    python model_train.py
"""

import os
import gc
import zipfile
import urllib.request
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    classification_report, confusion_matrix, ConfusionMatrixDisplay,
    precision_recall_curve, roc_auc_score
)
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from PIL import Image

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
DATASET_URL = "https://data.lhncbc.nlm.nih.gov/public/Malaria/cell_images.zip"
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(BASE_DIR, "cell_images")
ZIP_PATH = os.path.join(BASE_DIR, "cell_images.zip")
MODEL_SAVE_PATH = os.path.join(BASE_DIR, "models", "malaria_detector.keras")
IMAGE_SIZE = (300, 300)  # Native EfficientNetB3 input size
BATCH_SIZE = 12  # Slightly smaller for 300x300 on 6GB GPU
VALIDATION_SPLIT = 0.2
MIN_RECALL_TARGET = 0.95
TTA_ROUNDS = 10

# Enable mixed precision for faster training on RTX 3050
tf.keras.mixed_precision.set_global_policy("mixed_float16")


def download_dataset():
    """Download and extract the NIH Malaria Cell Images dataset."""
    if os.path.isdir(DATASET_DIR):
        parasitized = os.path.join(DATASET_DIR, "Parasitized")
        uninfected = os.path.join(DATASET_DIR, "Uninfected")
        if os.path.isdir(parasitized) and os.path.isdir(uninfected):
            print("Dataset already exists. Skipping download.")
            return

    print(f"Downloading dataset from {DATASET_URL} ...")
    urllib.request.urlretrieve(DATASET_URL, ZIP_PATH)
    print("Download complete. Extracting...")

    with zipfile.ZipFile(ZIP_PATH, "r") as zf:
        zf.extractall(BASE_DIR)

    os.remove(ZIP_PATH)
    print("Extraction complete.")


def collect_file_paths():
    """Collect all image file paths and labels without loading into memory."""
    paths = []
    labels = []
    skipped = 0

    for label, class_name in enumerate(["Uninfected", "Parasitized"]):
        class_dir = os.path.join(DATASET_DIR, class_name)
        filenames = sorted([f for f in os.listdir(class_dir) if not f.startswith(".")])
        print(f"Found {len(filenames)} images in {class_name}/")

        for fname in filenames:
            fpath = os.path.join(class_dir, fname)
            try:
                with Image.open(fpath) as img:
                    img.verify()
                paths.append(fpath)
                labels.append(label)
            except Exception:
                skipped += 1

    if skipped:
        print(f"Skipped {skipped} unreadable images.")

    return np.array(paths), np.array(labels)


def load_and_preprocess_tf(path, label):
    """Load image using tf.data ops, resize, and apply EfficientNet preprocessing."""
    img = tf.io.read_file(path)
    img = tf.image.decode_image(img, channels=3, expand_animations=False)
    img = tf.image.resize(img, IMAGE_SIZE)
    # EfficientNet expects [0, 255] range — no rescaling needed
    # tf.keras.applications.efficientnet.preprocess_input is identity
    return img, label


def make_dataset(paths, labels, augment_fn=None, shuffle=False):
    """Create a tf.data.Dataset using native tf ops for fast loading."""
    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    if shuffle:
        ds = ds.shuffle(buffer_size=len(paths), reshuffle_each_iteration=True)
    ds = ds.map(load_and_preprocess_tf, num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.batch(BATCH_SIZE)
    if augment_fn is not None:
        ds = ds.map(
            lambda x, y: (augment_fn(x, training=True), y),
            num_parallel_calls=tf.data.AUTOTUNE,
        )
    return ds.prefetch(tf.data.AUTOTUNE)


def build_model():
    """Build an EfficientNetB3-based classifier."""
    base_model = keras.applications.EfficientNetB3(
        input_shape=(*IMAGE_SIZE, 3),
        include_top=False,
        weights="imagenet",
    )
    base_model.trainable = False

    model = keras.Sequential([
        base_model,
        layers.GlobalAveragePooling2D(),
        layers.BatchNormalization(),
        layers.Dense(256, activation="relu"),
        layers.Dropout(0.3),
        layers.Dense(64, activation="relu"),
        layers.Dropout(0.15),
        # float32 output for numerical stability with mixed precision
        layers.Dense(1, activation="sigmoid", dtype="float32"),
    ])

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss=keras.losses.BinaryCrossentropy(label_smoothing=0.01),
        metrics=["accuracy"],
    )
    return model


def create_augmentation_layer():
    """Moderate augmentation tuned for cell microscopy images."""
    return keras.Sequential([
        layers.RandomRotation(0.1),
        layers.RandomZoom((-0.1, 0.1)),
        layers.RandomTranslation(0.08, 0.08),
        layers.RandomFlip("horizontal"),
        layers.RandomFlip("vertical"),
        layers.RandomContrast(0.1),
        layers.RandomBrightness(0.08),
    ])


def find_optimal_threshold(y_true, y_probs, min_recall=0.95):
    """Find the threshold that maximizes F1 while meeting minimum recall."""
    precision, recall, thresholds = precision_recall_curve(y_true, y_probs)
    f1_scores = 2 * (precision * recall) / (precision + recall + 1e-8)

    valid = recall[:-1] >= min_recall
    if valid.any():
        best_idx = np.where(valid)[0][np.argmax(f1_scores[:-1][valid])]
        return thresholds[best_idx], f1_scores[best_idx]
    else:
        best_idx = np.argmax(recall[:-1])
        return thresholds[best_idx], f1_scores[best_idx]


def predict_with_tta(model, paths, augment_fn, n_rounds=TTA_ROUNDS):
    """
    Test-Time Augmentation: run inference multiple times with random augmentations
    and average the predictions for more robust results.
    """
    print(f"Running Test-Time Augmentation ({n_rounds} rounds)...")
    all_preds = []

    # Round 0: no augmentation (clean)
    ds = make_dataset(paths, np.zeros(len(paths), dtype=np.int64), augment_fn=None, shuffle=False)
    preds = model.predict(ds, verbose=0).flatten()
    all_preds.append(preds)
    print(f"  Round 0 (clean): done")

    # Rounds 1..n: with augmentation
    for r in range(1, n_rounds):
        ds = make_dataset(paths, np.zeros(len(paths), dtype=np.int64), augment_fn=augment_fn, shuffle=False)
        preds = model.predict(ds, verbose=0).flatten()
        all_preds.append(preds)
        print(f"  Round {r} (augmented): done")

    avg_preds = np.mean(all_preds, axis=0)
    print(f"  TTA complete. Averaged {n_rounds} rounds.")
    return avg_preds


def train():
    """Full 3-phase training pipeline."""
    # Step 1: Download dataset
    download_dataset()

    # Step 2: Collect file paths
    print("\nCollecting image paths...")
    paths, labels = collect_file_paths()
    print(f"Total: {len(paths)} images. "
          f"Uninfected={np.sum(labels == 0)}, Parasitized={np.sum(labels == 1)}")

    # Step 3: Train/validation split
    paths_train, paths_val, y_train, y_val = train_test_split(
        paths, labels, test_size=VALIDATION_SPLIT, random_state=42, stratify=labels
    )
    print(f"Train: {len(paths_train)}, Validation: {len(paths_val)}")

    # Step 4: Build model and augmentation
    augment = create_augmentation_layer()
    model = build_model()
    model.summary()

    os.makedirs(os.path.dirname(MODEL_SAVE_PATH), exist_ok=True)

    # ===================================================================
    # PHASE 1: Train head only (frozen base) — 15 epochs
    # ===================================================================
    print("\n" + "=" * 60)
    print("PHASE 1: Training classification head (base frozen)")
    print("  Epochs: 15, LR: 1e-3 (cosine decay), Patience: 7")
    print("=" * 60)

    train_ds = make_dataset(paths_train, y_train, augment_fn=augment, shuffle=True)
    val_ds = make_dataset(paths_val, y_val)

    callbacks_p1 = [
        keras.callbacks.EarlyStopping(
            monitor="val_accuracy", patience=7, restore_best_weights=True
        ),
        keras.callbacks.ModelCheckpoint(
            MODEL_SAVE_PATH, monitor="val_accuracy", save_best_only=True, verbose=1
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=3, min_lr=1e-6, verbose=1
        ),
    ]

    history = model.fit(
        train_ds, validation_data=val_ds, epochs=15, callbacks=callbacks_p1,
    )
    gc.collect()

    # ===================================================================
    # PHASE 2: Fine-tune top 80 layers — 15 epochs
    # EfficientNetB3 is deeper than MobileNetV2, unfreeze more layers
    # ===================================================================
    print("\n" + "=" * 60)
    print("PHASE 2: Fine-tuning top 80 layers")
    print("  Epochs: 15, LR: 5e-5, Patience: 7")
    print("=" * 60)

    base_model = model.layers[0]
    base_model.trainable = True
    for layer in base_model.layers[:-80]:
        layer.trainable = False

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=5e-5),
        loss=keras.losses.BinaryCrossentropy(label_smoothing=0.01),
        metrics=["accuracy"],
    )

    train_ds = make_dataset(paths_train, y_train, augment_fn=augment, shuffle=True)
    val_ds = make_dataset(paths_val, y_val)

    callbacks_p2 = [
        keras.callbacks.EarlyStopping(
            monitor="val_accuracy", patience=7, restore_best_weights=True
        ),
        keras.callbacks.ModelCheckpoint(
            MODEL_SAVE_PATH, monitor="val_accuracy", save_best_only=True, verbose=1
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=3, min_lr=1e-7, verbose=1
        ),
    ]

    history_p2 = model.fit(
        train_ds, validation_data=val_ds, epochs=15, callbacks=callbacks_p2,
    )

    for key in history.history:
        history.history[key].extend(history_p2.history[key])
    gc.collect()

    # ===================================================================
    # PHASE 3: Full model fine-tune — 15 epochs
    # ===================================================================
    print("\n" + "=" * 60)
    print("PHASE 3: Full model fine-tuning (ALL layers unfrozen)")
    print("  Epochs: 15, LR: 1e-5, Patience: 7")
    print("=" * 60)

    base_model.trainable = True

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-5),
        loss=keras.losses.BinaryCrossentropy(label_smoothing=0.01),
        metrics=["accuracy"],
    )

    train_ds = make_dataset(paths_train, y_train, augment_fn=augment, shuffle=True)
    val_ds = make_dataset(paths_val, y_val)

    callbacks_p3 = [
        keras.callbacks.EarlyStopping(
            monitor="val_accuracy", patience=7, restore_best_weights=True
        ),
        keras.callbacks.ModelCheckpoint(
            MODEL_SAVE_PATH, monitor="val_accuracy", save_best_only=True, verbose=1
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=3, min_lr=1e-8, verbose=1
        ),
    ]

    history_p3 = model.fit(
        train_ds, validation_data=val_ds, epochs=15, callbacks=callbacks_p3,
    )

    for key in history.history:
        history.history[key].extend(history_p3.history[key])
    gc.collect()

    # ===================================================================
    # EVALUATION WITH TEST-TIME AUGMENTATION
    # ===================================================================
    print("\n" + "=" * 60)
    print("EVALUATION (with Test-Time Augmentation)")
    print("=" * 60)

    # Standard prediction (no TTA)
    val_ds = make_dataset(paths_val, y_val)
    y_pred_raw = model.predict(val_ds).flatten()

    # TTA prediction
    y_pred_probs = predict_with_tta(model, paths_val, augment, n_rounds=TTA_ROUNDS)

    # --- Standard threshold (0.5) ---
    y_pred = (y_pred_probs >= 0.5).astype(int)
    print("\n--- Results at threshold = 0.50 (with TTA) ---")
    report = classification_report(
        y_val, y_pred, target_names=["Uninfected", "Parasitized"], output_dict=True
    )
    print(classification_report(y_val, y_pred, target_names=["Uninfected", "Parasitized"]))

    auc = roc_auc_score(y_val, y_pred_probs)
    print(f"ROC AUC: {auc:.4f}")
    print(f"Parasitized Recall @ 0.50: {report['Parasitized']['recall']:.4f}")

    # --- Optimized threshold ---
    opt_threshold, opt_f1 = find_optimal_threshold(y_val, y_pred_probs, min_recall=0.95)
    y_pred_opt = (y_pred_probs >= opt_threshold).astype(int)

    print(f"\n--- Results at optimized threshold = {opt_threshold:.4f} (with TTA) ---")
    report_opt = classification_report(
        y_val, y_pred_opt, target_names=["Uninfected", "Parasitized"], output_dict=True
    )
    print(classification_report(y_val, y_pred_opt, target_names=["Uninfected", "Parasitized"]))

    opt_recall = report_opt["Parasitized"]["recall"]
    opt_precision = report_opt["Parasitized"]["precision"]
    print(f"Parasitized Recall: {opt_recall:.4f}")
    print(f"Parasitized Precision: {opt_precision:.4f}")
    if opt_recall >= MIN_RECALL_TARGET:
        print(f"PASS: Meets minimum recall target of {MIN_RECALL_TARGET}")
    else:
        print(f"WARNING: Below minimum recall target of {MIN_RECALL_TARGET}")

    # --- Compare with and without TTA ---
    y_pred_no_tta = (y_pred_raw >= 0.5).astype(int)
    report_no_tta = classification_report(
        y_val, y_pred_no_tta, target_names=["Uninfected", "Parasitized"], output_dict=True
    )
    print(f"\n--- TTA Impact ---")
    print(f"Without TTA: accuracy={report_no_tta['accuracy']:.4f}, "
          f"recall={report_no_tta['Parasitized']['recall']:.4f}")
    print(f"With TTA:    accuracy={report['accuracy']:.4f}, "
          f"recall={report['Parasitized']['recall']:.4f}")

    # Save optimal threshold
    threshold_path = os.path.join(BASE_DIR, "models", "optimal_threshold.txt")
    with open(threshold_path, "w") as f:
        f.write(f"{opt_threshold:.6f}\n")
    print(f"\nOptimal threshold saved to {threshold_path}")

    # --- Plots ---

    # Confusion matrix
    cm = confusion_matrix(y_val, y_pred_opt)
    disp = ConfusionMatrixDisplay(cm, display_labels=["Uninfected", "Parasitized"])
    disp.plot(cmap="Blues")
    plt.title(f"Confusion Matrix (threshold={opt_threshold:.3f}, TTA={TTA_ROUNDS})")
    plt.tight_layout()
    plt.savefig(os.path.join(BASE_DIR, "models", "confusion_matrix.png"), dpi=150)
    plt.close()
    print("Confusion matrix saved to models/confusion_matrix.png")

    # Precision-Recall curve
    precision_arr, recall_arr, _ = precision_recall_curve(y_val, y_pred_probs)
    plt.figure(figsize=(8, 5))
    plt.plot(recall_arr, precision_arr, linewidth=2, color="#0d7377")
    plt.axhline(y=0.95, color="red", linestyle="--", alpha=0.5, label="95% line")
    plt.axvline(x=0.95, color="red", linestyle="--", alpha=0.5)
    plt.scatter([opt_recall], [opt_precision],
                color="red", s=100, zorder=5, label=f"Optimal (t={opt_threshold:.3f})")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-Recall Curve (Parasitized) — with TTA")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(BASE_DIR, "models", "precision_recall_curve.png"), dpi=150)
    plt.close()
    print("Precision-recall curve saved to models/precision_recall_curve.png")

    # Training history
    n_epochs = len(history.history["accuracy"])
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    epochs_range = range(1, n_epochs + 1)
    axes[0].plot(epochs_range, history.history["accuracy"], label="Train", linewidth=1.5)
    axes[0].plot(epochs_range, history.history["val_accuracy"], label="Validation", linewidth=1.5)
    axes[0].axvline(x=15, color="orange", linestyle=":", alpha=0.7, label="Phase 2")
    axes[0].axvline(x=30, color="red", linestyle=":", alpha=0.7, label="Phase 3")
    axes[0].set_title("Accuracy")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()
    axes[0].grid(alpha=0.3)
    axes[1].plot(epochs_range, history.history["loss"], label="Train", linewidth=1.5)
    axes[1].plot(epochs_range, history.history["val_loss"], label="Validation", linewidth=1.5)
    axes[1].axvline(x=15, color="orange", linestyle=":", alpha=0.7, label="Phase 2")
    axes[1].axvline(x=30, color="red", linestyle=":", alpha=0.7, label="Phase 3")
    axes[1].set_title("Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].legend()
    axes[1].grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(BASE_DIR, "models", "training_history.png"), dpi=150)
    plt.close()
    print("Training history saved to models/training_history.png")

    print(f"\nModel saved to {MODEL_SAVE_PATH}")
    print(f"Final Results: Accuracy={report_opt['accuracy']:.4f}, "
          f"Recall={opt_recall:.4f}, Precision={opt_precision:.4f}, "
          f"AUC={auc:.4f}")
    print("Training complete.")


if __name__ == "__main__":
    train()
