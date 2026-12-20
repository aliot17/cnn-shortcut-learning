""" Train a CNN that separates normal nuclei (2 dots) from tumor nuclei (>=3 dots)

Usage: python train_cells.py [--train_dir training] [--epochs 30]

Outputs: cell_classifier.keras, examples.png, training_curves.png
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

IMG_SIZE = (224, 224)
CLASS_NAMES = ["normal", "tumor"]  # fixed order -> label 0 = normal, 1 = tumor
SEED = 42


def count_images(train_dir):
    # Task A1: images per class
    exts = {".png", ".jpg", ".jpeg", ".bmp", ".gif"}
    for cls in CLASS_NAMES:
        n = sum(1 for p in (train_dir / cls).iterdir() if p.suffix.lower() in exts)
        print(f"  {cls:7s}: {n} images")


def load_datasets(train_dir, batch_size):
    # Task A3: 80/20 split, same seed for both subsets so they don't overlap
    common = dict(
        validation_split=0.2, seed=SEED, image_size=IMG_SIZE, batch_size=batch_size,
        label_mode="binary", class_names=CLASS_NAMES,
    )
    train_ds = keras.utils.image_dataset_from_directory(train_dir, subset="training", **common)
    val_ds = keras.utils.image_dataset_from_directory(train_dir, subset="validation", **common)
    return train_ds, val_ds


def show_examples(ds, out="examples.png"):
    # Task A2: a grid of example images with their labels
    images, labels = next(iter(ds))
    n = min(8, len(images))
    plt.figure(figsize=(12, 6))
    for i in range(n):
        plt.subplot(2, 4, i + 1)
        plt.imshow(images[i].numpy().astype("uint8"))
        plt.title(CLASS_NAMES[int(labels[i][0])])
        plt.axis("off")
    plt.tight_layout()
    plt.savefig(out)
    plt.close()
    print(f"  saved {out}")


def conv_block(filters):
    # Conv2D -> BatchNorm -> ReLU -> MaxPool
    # BatchNorm keeps training stable on small datasets, where a plain CNN can sit at chance level for many epochs
    return [
        layers.Conv2D(filters, 3, padding="same", use_bias=False),
        layers.BatchNormalization(momentum=0.9),  # default 0.99 lags badly with few batches per epoch
        layers.Activation("relu"),
        layers.MaxPooling2D(),
    ]


def build_model():
    # Task B: small CNN, augmented with flips/rotations (don't change the dot count)
    # they are only active during training

    augment = keras.Sequential([
        layers.RandomFlip("horizontal_and_vertical"),
        layers.RandomRotation(0.25),
    ], name="augmentation")

    model = keras.Sequential([
        keras.Input(shape=IMG_SIZE + (3,)),
        augment,
        layers.Rescaling(1.0 / 255),
        *conv_block(16),
        *conv_block(32),
        *conv_block(64),
        *conv_block(64),
        layers.Dropout(0.3),
        layers.GlobalAveragePooling2D(),
        layers.Dense(64, activation="relu"),
        layers.Dropout(0.3),
        layers.Dense(1, activation="sigmoid"),
    ])
    model.compile(optimizer=keras.optimizers.Adam(1e-3),
                  loss="binary_crossentropy", metrics=["accuracy"])
    return model


def plot_history(history, out="training_curves.png"):
    h = history.history
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    ax1.plot(h["loss"], label="train"); ax1.plot(h["val_loss"], label="validation")
    ax1.set_title("Loss"); ax1.set_xlabel("epoch"); ax1.legend()
    ax2.plot(h["accuracy"], label="train"); ax2.plot(h["val_accuracy"], label="validation")
    ax2.set_title("Accuracy"); ax2.set_xlabel("epoch"); ax2.legend()
    plt.tight_layout(); plt.savefig(out); plt.close()
    print(f"  saved {out}")


def evaluate(model, val_ds):
    # Task C: validation accuracy plus a confusion matrix at threshold 0.5
    y_true, y_prob = [], []
    for images, labels in val_ds:
        y_prob.extend(model.predict(images, verbose=0).ravel())
        y_true.extend(labels.numpy().ravel())
    y_true = np.array(y_true).astype(int)
    y_pred = (np.array(y_prob) >= 0.5).astype(int)
    tn = int(((y_true == 0) & (y_pred == 0)).sum()); fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum()); tp = int(((y_true == 1) & (y_pred == 1)).sum())
    print(f"  validation accuracy: {(tp + tn) / len(y_true):.3f}  (n={len(y_true)})")
    print("  confusion matrix (rows = true, cols = predicted):")
    print(f"              normal  tumor")
    print(f"    normal    {tn:6d} {fp:6d}")
    print(f"    tumor     {fn:6d} {tp:6d}")
    if tp + fn:
        print(f"  sensitivity (tumors caught): {tp / (tp + fn):.3f}")
    if tn + fp:
        print(f"  specificity (normals kept):  {tn / (tn + fp):.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train_dir", default="training")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--model_out", default="cell_classifier.keras")
    args = ap.parse_args()
    train_dir = Path(args.train_dir)
    tf.keras.utils.set_random_seed(SEED)

    print("Task A: inspect & prepare data")
    count_images(train_dir)
    train_ds, val_ds = load_datasets(train_dir, args.batch_size)
    show_examples(train_ds)
    train_ds = train_ds.cache().prefetch(tf.data.AUTOTUNE)
    val_ds = val_ds.cache().prefetch(tf.data.AUTOTUNE)

    print("Task B: build model")
    model = build_model()
    model.summary()

    print("Task C: train & evaluate")
    callbacks = [
        # Stop when validation loss stops improving and keep the best weights -> limits overfitting.
        keras.callbacks.EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True),
    ]
    history = model.fit(train_ds, validation_data=val_ds, epochs=args.epochs, callbacks=callbacks, verbose=2)
    plot_history(history)
    evaluate(model, val_ds)

    model.save(args.model_out)
    print(f"Saved model to {args.model_out}")


if __name__ == "__main__":
    main()
