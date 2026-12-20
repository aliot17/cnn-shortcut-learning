"""Task D: apply the trained model to unlabeled patient images

Usage: python predict_cells.py [--model cell_classifier.keras] [--patient_dir patient_data] [--threshold 0.5]

Outputs: predictions.csv (filename, prob_tumor, predicted_label) and predicted_tumors/ with copies of every image classified as tumor
"""

import argparse
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from tensorflow import keras

IMG_SIZE = (224, 224)
EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".gif"}


def load_image(path):
    # same preprocessing as training: RGB, 224x224, raw 0-255 values
    img = Image.open(path).convert("RGB").resize(IMG_SIZE, Image.BILINEAR)
    return np.asarray(img, dtype="float32")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="cell_classifier.keras")
    ap.add_argument("--patient_dir", default="patient_data")
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--out_csv", default="predictions.csv")
    ap.add_argument("--tumor_dir", default="predicted_tumors")
    args = ap.parse_args()

    model = keras.models.load_model(args.model)
    files = sorted(p for p in Path(args.patient_dir).iterdir() if p.suffix.lower() in EXTS)
    if not files:
        raise SystemExit(f"No images found in {args.patient_dir}/")

    batch = np.stack([load_image(p) for p in files])
    probs = model.predict(batch, verbose=0).ravel()
    labels = (probs >= args.threshold).astype(int)

    df = pd.DataFrame({"filename": [p.name for p in files],
                       "prob_tumor": probs.round(4),
                       "predicted_label": labels})
    df.to_csv(args.out_csv, index=False)

    tumor_dir = Path(args.tumor_dir)
    if tumor_dir.exists():
        shutil.rmtree(tumor_dir)
    tumor_dir.mkdir()
    for p, lab in zip(files, labels):
        if lab == 1:
            shutil.copy2(p, tumor_dir / p.name)

    print(f"{len(files)} patient images: {labels.sum()} tumor, {len(files) - labels.sum()} normal "
          f"(threshold {args.threshold})")
    print(f"Saved {args.out_csv}; tumor images copied to {tumor_dir}/")


if __name__ == "__main__":
    main()
