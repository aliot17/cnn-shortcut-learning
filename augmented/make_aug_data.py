"""Build a training set where dot size no longer predicts the label.

Splits the original images 80/20 by file (so no variant of a validation image
leaks into training), then writes each training image plus versions with the
dots grown or shrunk. Variants whose dot count changes (merged or vanished
dots) are dropped, so every label stays correct.

Usage: python make_aug_data.py [--src ../baseline/training] [--out data]
Outputs: data/train/{normal,tumor}/, data/val/{normal,tumor}/ (all 224x224 PNG)
"""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

IMG_SIZE = (224, 224)
CLASS_NAMES = ["normal", "tumor"]
SIZE_STEPS = (-1, 2, 4)  # pixels of erosion (<0) or dilation (>0)
SEED = 42


def load(path):
    return np.asarray(Image.open(path).convert("RGB").resize(IMG_SIZE, Image.BILINEAR), dtype=np.uint8)


def dot_mask(a):
    r, g, b = (a[..., i].astype(int) for i in range(3))
    return (r > 150) & (b > 150) & (g < 120)


def resize_dots(a, px):
    """Grow (px > 0) or shrink (px < 0) the magenta dots; None if the count changes."""
    m = dot_mask(a)
    n = ndimage.label(m)[1]
    color = a[m].mean(0)
    out = a.copy()
    if px > 0:
        m2 = ndimage.binary_dilation(m, iterations=px)
    else:
        # Paint the old dots with the surrounding nucleus colour, then draw the eroded ones.
        ring = ndimage.binary_dilation(m, iterations=3) & ~m
        out[m] = a[ring].mean(0)
        m2 = ndimage.binary_erosion(m, iterations=-px)
    if ndimage.label(m2)[1] != n:
        return None
    out[m2] = color
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="../baseline/training")
    ap.add_argument("--out", default="data")
    args = ap.parse_args()
    rng = np.random.default_rng(SEED)

    for cls in CLASS_NAMES:
        files = sorted((Path(args.src) / cls).iterdir())
        files = [files[i] for i in rng.permutation(len(files))]
        n_val = len(files) // 5
        splits = {"val": files[:n_val], "train": files[n_val:]}
        for split, paths in splits.items():
            out_dir = Path(args.out) / split / cls
            out_dir.mkdir(parents=True, exist_ok=True)
            written = dropped = 0
            for p in paths:
                a = load(p)
                Image.fromarray(a).save(out_dir / f"{p.stem}.png")
                written += 1
                if split == "val":
                    continue
                for px in SIZE_STEPS:
                    v = resize_dots(a, px)
                    if v is None:
                        dropped += 1
                        continue
                    Image.fromarray(v).save(out_dir / f"{p.stem}_dots{px:+d}.png")
                    written += 1
            print(f"{split:5s} {cls:6s}: {written} images ({dropped} variants dropped, dot count changed)")


if __name__ == "__main__":
    main()
