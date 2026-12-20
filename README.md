# Did the CNN learn to count? Shortcut learning in a cell classifier

A convolutional network classifies synthetic cell images as tumor or normal (tumor cells have more magenta dots). It reaches 99.9% validation accuracy, but controlled tests show it learned the *amount of magenta*, not the number of dots. A second model trained with targeted augmentation removes both shortcuts.

Coursework for *Bioinformatics for Clinical Applications*, MSc Bioinformatics, FH Campus Wien, November 2026.

## Results

Share of held-out validation cells called tumor, with the number of dots unchanged:

| Test | Baseline model | Augmented model |
|---|---|---|
| Normal cells, dots +2 / +4 px | 99% / 100% | 0% / 0% |
| Tumor cells, dots recoloured yellow-green | 0% | 100% |
| Tumor cells, inverted (fluorescence look) | 0% | 100% |
| Validation accuracy (original / random colours) | 99.9% / not tested | 99.8% / 98.8% |

Full table: [`augmented/compare_log.txt`](augmented/compare_log.txt).

**What happened.** In the training data, dot count and total dot area are confounded, so area alone separates the classes. Enlarging the dots of normal cells, without adding any, flipped them to tumor. Recolouring the dots of tumor cells flipped them to normal.

**The fix.** `make_aug_data.py` adds copies of every training image with dots grown or shrunk, and drops any copy whose dot count changed, so dot area no longer separates the classes. `train_cells_v2.py` also applies random colour changes to each epoch: inversion, channel swaps, hue, grayscale and contrast. On the synthetic images, the augmented model's predictions no longer depend on dot size or colour.

**What it still can't do.** On two real screenshots, both models fail, in opposite directions: the baseline calls every unfamiliar image normal, the augmented model calls every unfamiliar image tumor. Synthetic images have one clean style, so they cannot teach features that hold on real microscopy.

## Model

224×224×3 input → random flips and rotation → `Rescaling(1/255)` → four Conv2D → BatchNorm → ReLU → MaxPool blocks (16/32/64/64 filters) → Dropout(0.3) → GlobalAveragePooling → Dense(64) → Dropout(0.3) → Dense(1, sigmoid). Binary cross-entropy, Adam, 80/20 split, early stopping on validation loss.

## Repository

```
baseline/    train_cells.py, predict_cells.py, the trained model, logs and training curves
augmented/   make_aug_data.py, train_cells_v2.py, compare_models.py, the augmented model, logs
```

The course images are not included. To rerun, put them in `baseline/training/{normal,tumor}/` and `baseline/patient_data/`.

```bash
pip install -r requirements.txt

cd baseline
python train_cells.py --train_dir training
python predict_cells.py --model cell_classifier.keras --patient_dir patient_data

cd ../augmented
python make_aug_data.py --src ../baseline/training --out data
python train_cells_v2.py
python compare_models.py ../baseline/cell_classifier.keras cell_classifier_v2.keras
```

Author: Konstantin Zilberburg
