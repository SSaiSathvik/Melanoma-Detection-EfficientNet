# Melanoma classification with EfficientNet

[![Verification](https://github.com/SSaiSathvik/Melanoma-Detection-EfficientNet/actions/workflows/check.yml/badge.svg)](https://github.com/SSaiSathvik/Melanoma-Detection-EfficientNet/actions/workflows/check.yml) ![Stack](https://img.shields.io/badge/Python-TensorFlow%20%C2%B7%20EfficientNet%20B1-494484)

EfficientNet-B1 achieved **83.06% accuracy** and **84.1% melanoma sensitivity** on the [ISIC 2019 validation split](results/B1.txt). It classified 3,619 of 4,357 images correctly and detected 1,116 of 1,327 melanomas. The same split was used for checkpoint selection, so these are validation results. This project is for research and education only.

## Training code

Browse the [models folder](models/) for the three original implementations.

| Backbone | Original script | Run from the repository root |
|---|---|---|
| EfficientNet-B0 | [B0 training code](models/EfficientNetB0/train.py) | `python models/EfficientNetB0/train.py` |
| EfficientNet-B1 | [B1 training code](models/EfficientNetB1/train.py) | `python models/EfficientNetB1/train.py` |
| EfficientNet-B2 | [B2 training code](models/EfficientNetB2/train.py) | `python models/EfficientNetB2/train.py` |

The original scripts retain the project training logic with portable paths. They read `data/train` and `data/val`, and write to `runs/original/B0`, `B1` or `B2`. The historical variable `test_dir` points to validation data because the scripts use it for model selection. Their default binary precision, recall and F1 refer to non-melanoma (class 1).

For a new experiment with separate test data, follow the [shared workflow](#run-a-new-experiment) in [experiment.py](experiment.py).

## Original validation results

The 4,357 images included 1,327 melanoma and 3,030 non-melanoma examples. Each model used a 0.5 threshold. Sensitivity, precision and F1 below refer to melanoma.

| Model | Input | Accuracy | Sensitivity | Precision | F1 | ROC AUC |
|---|---:|---:|---:|---:|---:|---:|
| [B0](results/B0.txt) | 224 × 224 | 82.86% | 84.33% | 67.49% | 74.97% | 0.9118 |
| [B1](results/B1.txt) | 240 × 240 | **83.06%** | 84.10% | **67.92%** | **75.15%** | **0.9137** |
| [B2](results/B2.txt) | 260 × 260 | 82.17% | **84.93%** | 66.14% | 74.36% | 0.9126 |

### B1 confusion matrix

| Actual class | Predicted melanoma | Predicted non-melanoma |
|---|---:|---:|
| Melanoma | 1,116 | 211 |
| Non-melanoma | 527 | 2,503 |

Run `python audit.py` with the Python standard library to recalculate the percentages from all three matrices. The ROC AUC values come from the saved final evaluation files. Reconstructing ROC or precision-recall curves requires per-image scores, which were absent from the archive.

![Training and validation ROC AUC and loss across 17 epochs for B1](results/B1.svg)

B1 validation AUC peaked at epoch 11. Training AUC continued to rise as validation loss increased, suggesting overfitting. See the extracted epoch logs for [B0](results/B0.csv) and [B1](results/B1.csv).

### Interpreting the results

- The original scripts passed the folder named `test` as validation data for checkpoint selection, learning-rate scheduling and early stopping. They then scored the selected checkpoints on the same images. The table above therefore reports validation performance only.
- The original sigmoid output scores **non-melanoma** (class 1). The model predicts melanoma (class 0) at or below 0.5. For example, B1 sensitivity is 1,116 / 1,327. The original class-1 recall of 82.61% measures specificity for melanoma.
- The training logs for B0 and B1 list 14,439 training images. The original sampling manifest and patient-level split information are unavailable. The exact split and absence of overlap cannot be verified. Small differences between models may reflect sampling or training variation.
- These are validation results, and performance may not carry over to other datasets.

## Run a new experiment

[experiment.py](experiment.py) consolidates the three original training scripts and separates model selection from final evaluation. The original validation results predate this refactor.

1. Use Python 3.12 in a virtual environment. Install with `python -m pip install -r requirements.txt`. The original checkpoints used Keras 2.15. The script uses TensorFlow 2.16 with its legacy Keras interface.
2. Obtain the **2019 training images and ground truth** from the [ISIC Challenge data page](https://challenge.isic-archive.com/data/). Follow the dataset terms and attribution instructions. Match images to labels by image ID. Place confirmed MEL examples in `Melanoma` and other known diagnoses in `Non Melanoma`. Exclude ambiguous or missing labels.
3. Prepare separate `data/train`, `data/val` and `data/test` folders, each with the two class folders above. Keep related images together using patient or lesion identifiers where available. Check for duplicate images across splits and save the split manifest locally. The loader assumes these checks have been completed.
4. Train with a fresh output directory per run. The first run downloads ImageNet weights. Choose the model using validation data and reserve the test folder for the final evaluation.

```sh
python experiment.py train data B0 runs/B0
python experiment.py train data B1 runs/B1
python experiment.py train data B2 runs/B2

# Example if B1 was selected
python experiment.py evaluate runs/B1/best.keras data/test runs/B1-evaluation
python experiment.py predict runs/B1/best.keras example.jpg
```

Training saves the best validation-AUC checkpoint and per-phase CSV logs. Evaluation writes a classification report, confusion matrix, ROC curve and precision-recall curve. The prediction command prints an uncalibrated research score. Images and weights are excluded from this repository.

### Architecture

```mermaid
flowchart TD
  I[RGB image] --> A[EfficientNet B0 · 224 × 224]
  I --> B[EfficientNet B1 · 240 × 240]
  I --> C[EfficientNet B2 · 260 × 260]
  A --> P[Global average pooling]
  B --> P
  C --> P
  P --> N[Batch normalization]
  N --> D[Seven dense layers with Swish and dropout]
  D --> S[Sigmoid score for non-melanoma]
  S --> T{Score above 0.5?}
  T -->|Yes| X[Non-melanoma]
  T -->|No| Y[Melanoma]
```

The three branches represent separate experiments. Each run uses one backbone with its own classifier head.

### Prediction examples

Run `python example.py runs/B1/best.keras` to test the input and output path on two generated patches. These are the recorded results from the original private B1 checkpoint, using a temporary copy with Windows path separators normalized for Linux.

| Synthetic input | Melanoma score | Output label |
|---|---:|---|
| Gray RGB (128, 128, 128) | 0.3974 | Non Melanoma |
| Tan RGB (195, 143, 107) | 0.0398 | Non Melanoma |

These patches contain no lesions. Their scores demonstrate how the software handles inputs and have no diagnostic meaning. New training runs will give different scores.

### Before an independent evaluation

The original ISIC split manifest is unavailable. For a new study, keep a private `data/manifest.csv` containing `path,patient_id,lesion_id`. Each path is relative to `data/`, for example `test/Melanoma/sample.jpg`. Use stable, de-identified grouping IDs from the source data. Never invent missing identifiers.

Run `python check_splits.py data data/manifest.csv` before fitting. The audit checks for repeated patient IDs, lesion IDs and exact file copies across splits. It also checks that both classes exist and every image appears in the manifest. It cannot detect all re-encoded duplicates or establish that a prior checkpoint never saw these images. Reserve a documented unseen test cohort before training and run the evaluation command once after selecting the model.

[Split audit tests](test_splits.py) · [Related review publication](https://doi.org/10.38124/ijisrt/26feb510)

### Model design

Each backbone feeds global average pooling and batch normalization, followed by seven Swish dense layers (256, 128, 128, 64, 64, 32, 32 units), dropout and a sigmoid output. Training uses balanced class weights, binary cross-entropy and Adam with batches of 32. The head trains for five epochs at 0.0001, followed by up to 15 epochs of fine-tuning at 0.00001. Backbone batch normalization stays in inference mode.

Run `python smoke.py` to build all three networks with random weights and check the prediction, checkpoint and evaluation paths using synthetic images. This checks software behavior only.
