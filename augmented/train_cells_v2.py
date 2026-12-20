"""Train a CNN meant to count dots rather than measure magenta.

Differences from v1 (../baseline/train_cells.py):
- training data includes copies with grown/shrunk dots (make_aug_data.py),
  so total dot area no longer separates the classes;
- random colour changes each epoch (inversion, channel swaps, hue, grayscale,
  brightness/contrast), so dot colour carries no label information;
- random zoom-in, since real nuclei fill more of the frame.

Usage: python train_cells_v2.py [--data data] [--epochs 30]
Outputs: cell_classifier_v2.keras, training_curves_v2.png, augmented_examples.png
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
CLASS_NAMES = ["normal", "tumor"]
SEED = 42
PERMUTATIONS = tf.constant([[0, 1, 2], [0, 2, 1], [1, 0, 2], [1, 2, 0], [2, 0, 1], [2, 1, 0]])


def colour_jitter(image, label):
    """Per-image colour changes on 0-255 RGB. Applied only to the training set."""
    x = image / 255.0
    x = tf.cond(tf.random.uniform([]) < 0.5, lambda: 1.0 - x, lambda: x)  # bright-field <-> dark-field
    perm = PERMUTATIONS[tf.random.uniform([], 0, 6, dtype=tf.int32)]
    x = tf.gather(x, perm, axis=-1)
    x = tf.image.random_hue(x, 0.5)
    x = tf.image.random_saturation(x, 0.4, 1.6)
    x = tf.image.random_brightness(x, 0.2)
    x = tf.image.random_contrast(x, 0.6, 1.4)
    x = tf.cond(tf.random.uniform([]) < 0.2,
                lambda: tf.image.grayscale_to_rgb(tf.image.rgb_to_grayscale(x)), lambda: x)
    return tf.clip_by_value(x, 0.0, 1.0) * 255.0, label


def load_split(path, batch_size, shuffle):
    return keras.utils.image_dataset_from_directory(
        path, image_size=IMG_SIZE, batch_size=batch_size, label_mode="binary",
        class_names=CLASS_NAMES, shuffle=shuffle, seed=SEED,
    )


def show_augmented(ds, out="augmented_examples.png"):
    images, labels = next(iter(ds))
    plt.figure(figsize=(12, 6))
    for i in range(min(8, len(images))):
        plt.subplot(2, 4, i + 1)
        plt.imshow(images[i].numpy().astype("uint8"))
        plt.title(CLASS_NAMES[int(labels[i][0])])
        plt.axis("off")
    plt.tight_layout(); plt.savefig(out); plt.close()
    print(f"  saved {out}")


def conv_block(filters):
    return [
        layers.Conv2D(filters, 3, padding="same", use_bias=False),
        layers.BatchNormalization(momentum=0.9),
        layers.Activation("relu"),
        layers.MaxPooling2D(),
    ]


def build_model():
    # Geometric augmentation lives in the model (standard layers, inactive at
    # prediction time); colour jitter lives in the input pipeline instead.
    augment = keras.Sequential([
        layers.RandomFlip("horizontal_and_vertical"),
        layers.RandomRotation(0.25),
        layers.RandomZoom((-0.3, 0.1)),  # negative = zoom in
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


def plot_history(history, out="training_curves_v2.png"):
    h = history.history
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    ax1.plot(h["loss"], label="train"); ax1.plot(h["val_loss"], label="validation")
    ax1.set_title("Loss"); ax1.set_xlabel("epoch"); ax1.legend()
    ax2.plot(h["accuracy"], label="train"); ax2.plot(h["val_accuracy"], label="validation")
    ax2.set_title("Accuracy"); ax2.set_xlabel("epoch"); ax2.legend()
    plt.tight_layout(); plt.savefig(out); plt.close()
    print(f"  saved {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--model_out", default="cell_classifier_v2.keras")
    args = ap.parse_args()
    tf.keras.utils.set_random_seed(SEED)
    data = Path(args.data)

    train_ds = load_split(data / "train", args.batch_size, shuffle=True)
    val_ds = load_split(data / "val", args.batch_size, shuffle=False)
    train_ds = train_ds.unbatch().map(colour_jitter, num_parallel_calls=tf.data.AUTOTUNE).batch(args.batch_size)
    # A colour-jittered copy of validation (drawn once, then cached) measures
    # colour-independent accuracy and drives early stopping.
    val_jit = val_ds.unbatch().map(colour_jitter).batch(args.batch_size).cache()
    show_augmented(train_ds)
    train_ds = train_ds.prefetch(tf.data.AUTOTUNE)

    model = build_model()
    callbacks = [keras.callbacks.EarlyStopping(monitor="val_loss", patience=8, restore_best_weights=True)]
    history = model.fit(train_ds, validation_data=val_jit, epochs=args.epochs, callbacks=callbacks, verbose=2)
    plot_history(history)

    for name, ds in [("original colours", val_ds), ("colour-jittered", val_jit)]:
        y_true, y_prob = [], []
        for x, y in ds:
            y_prob.extend(model.predict(x, verbose=0).ravel()); y_true.extend(y.numpy().ravel())
        acc = np.mean((np.array(y_prob) >= 0.5) == np.array(y_true).astype(bool))
        print(f"  validation accuracy, {name}: {acc:.3f} (n={len(y_true)})")

    model.save(args.model_out)
    print(f"Saved model to {args.model_out}")


if __name__ == "__main__":
    main()
