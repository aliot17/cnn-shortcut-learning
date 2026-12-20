"""Compare models on what they actually learned.

For each model: dot-size and dot-colour probes on held-out validation images
(dot count unchanged), the two real screenshots, and the patient tumor list.

Usage: python compare_models.py model1.keras [model2.keras ...]
"""

import sys
from pathlib import Path

import numpy as np
from PIL import Image
from tensorflow import keras

from make_aug_data import IMG_SIZE, dot_mask, load, resize_dots

VAL = Path("data/val")
PATIENTS = Path("../baseline/patient_data")
N_PER_CLASS = 100


def recolour(a, rgb):
    out = a.copy()
    out[dot_mask(a)] = rgb
    return out


def build_probes():
    rng = np.random.default_rng(0)
    probes = {}
    for cls in ["normal", "tumor"]:
        files = sorted((VAL / cls).iterdir())
        imgs = [load(files[i]) for i in rng.choice(len(files), N_PER_CLASS, replace=False)]
        probes[(cls, "original")] = imgs
        for px in (-1, 2, 4):
            variants = [v for v in (resize_dots(a, px) for a in imgs) if v is not None]
            probes[(cls, f"dots {px:+d} px")] = variants
        probes[(cls, "yellow-green dots")] = [recolour(a, (200, 230, 60)) for a in imgs]
        # Fluorescence look: inverted image -> dark background, bright dots.
        probes[(cls, "inverted")] = [255 - a for a in imgs]
    return probes


def predict(model, imgs):
    return model.predict(np.stack(imgs).astype("float32"), batch_size=64, verbose=0).ravel()


def main():
    models = {Path(p).name: keras.models.load_model(p) for p in sys.argv[1:]}
    probes = build_probes()
    names = list(models)

    print(f"\nShare predicted tumor (held-out validation cells, dot count unchanged)")
    print(f"{'':28s}" + "".join(f"{n[:22]:>24s}" for n in names))
    for (cls, probe), imgs in probes.items():
        row = f"{cls:6s} {probe:18s} n={len(imgs):3d}"
        for m in models.values():
            row += f"{np.mean(predict(m, imgs) >= 0.5):24.2f}"
        print(row)

    print("\nReal screenshots, p(tumor)")
    shots = sorted(PATIENTS.glob("Screenshot_*"))
    imgs = [np.asarray(Image.open(p).convert("RGB").resize(IMG_SIZE, Image.BILINEAR)) for p in shots]
    for name, m in models.items():
        print(f"  {name:28s} " + "  ".join(f"{p.stem}={q:.3f}" for p, q in zip(shots, predict(m, imgs))))

    print("\nPatient data (tumor if p >= 0.5)")
    files = sorted(p for p in PATIENTS.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg"})
    imgs = [np.asarray(Image.open(p).convert("RGB").resize(IMG_SIZE, Image.BILINEAR)) for p in files]
    tumor_sets = {}
    for name, m in models.items():
        p = predict(m, imgs)
        tumor_sets[name] = {f.name for f, q in zip(files, p) if q >= 0.5}
        unsure = int(np.sum((p > 0.2) & (p < 0.8)))
        print(f"  {name:28s} {len(tumor_sets[name])} tumor, {unsure} uncertain (0.2<p<0.8)")
    if len(names) > 1:
        a, b = tumor_sets[names[0]], tumor_sets[names[-1]]
        print(f"  only {names[0]}: {sorted(a - b)}")
        print(f"  only {names[-1]}: {sorted(b - a)}")


if __name__ == "__main__":
    main()
