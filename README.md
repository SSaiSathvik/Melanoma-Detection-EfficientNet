# Melanoma Classification with EfficientNet

[![Verification](https://github.com/SSaiSathvik/Melanoma-Detection-EfficientNet/actions/workflows/check.yml/badge.svg)](https://github.com/SSaiSathvik/Melanoma-Detection-EfficientNet/actions/workflows/check.yml) ![Stack](https://img.shields.io/badge/Python-TensorFlow%20%C2%B7%20Keras-494484) [![Reported test results](https://img.shields.io/badge/Reported%20test%20results-166564)](#reported-test-results)

**EfficientNet-B1 · Reported final test results**

On 4,357 ISIC 2019 test images, B1 achieved **83.06% accuracy** and **84.10% melanoma sensitivity**. It correctly classified 3,619 images and detected 1,116 of 1,327 melanomas.

Which model caught the most melanomas? **B2 detected 11 more than B1**, but it also flagged 50 more non-melanoma images as melanoma. B1 had the highest accuracy and ROC AUC of the three models.

## Reported test results

The table summarizes the final classification reports supplied for the project. The archived scripts reuse evaluation data for model selection, so the independence of the reported test set is unverified. [See split details](#experiment-design).

| Model | Input | Accuracy | Sensitivity | Precision | F1 | ROC AUC |
|---|---:|---:|---:|---:|---:|---:|
| [B0](results/B0.txt) | 224 × 224 | 82.86% | 84.33% | 67.49% | 74.97% | 0.9118 |
| [B1](results/B1.txt) | 240 × 240 | **83.06%** | 84.10% | **67.92%** | **75.15%** | **0.9137** |
| [B2](results/B2.txt) | 260 × 260 | 82.17% | **84.93%** | 66.14% | 74.36% | 0.9126 |

Melanoma is the positive class for sensitivity, precision and F1. All three models used a 0.5 threshold. The reported test set contained 1,327 melanomas and 3,030 non-melanomas.

### Training history

![Training and validation ROC AUC and loss across 17 epochs for EfficientNet-B1](results/B1.svg)

B1’s validation AUC peaked at epoch 11. Training AUC continued to rise as validation loss increased, suggesting overfitting.

[B0 training log](results/B0.csv) · [B1 training log](results/B1.csv) · [Metrics audit](audit.py) · [Related review paper](https://doi.org/10.38124/ijisrt/26feb510)

## Experiment design

- **Reported split** — The project reports 14,439 ISIC 2019 images as the training pool and 4,357 as the final test set. Reserving 15% of the training pool for validation gives 2,166 validation images and 12,273 for fitting, rounded to whole images.
- **Archived runs** — The [archived scripts](https://github.com/SSaiSathvik/Melanoma-Detection-EfficientNet/tree/48372b73babc42347eb512c50974ae37a1888a1e/models) pass the same dataset to both model selection and prediction. The original split manifest is unavailable. The updated workflow has not been used to reproduce the archived scores.
- **Current workflow** — Only the 15% validation subset guides checkpoint selection, learning-rate scheduling and early stopping. The separate test folder is reserved for final evaluation.
- **Training** — Each run used one ImageNet-pretrained backbone, balanced class weights, binary cross-entropy and Adam with batches of 32. The classification head trained for five epochs at a learning rate of 0.0001, followed by up to 15 epochs of fine-tuning at 0.00001.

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

The classifier uses seven dense layers with 256, 128, 128, 64, 64, 32 and 32 units. Backbone batch normalization stays in inference mode.

### Training scripts

| Backbone | Training entry point | Run from the repository root |
|---|---|---|
| EfficientNet-B0 | [B0 training code](models/EfficientNetB0/train.py) | `python models/EfficientNetB0/train.py` |
| EfficientNet-B1 | [B1 training code](models/EfficientNetB1/train.py) | `python models/EfficientNetB1/train.py` |
| EfficientNet-B2 | [B2 training code](models/EfficientNetB2/train.py) | `python models/EfficientNetB2/train.py` |

After [preparing the data](#prepare-the-data), use these shortcuts or the equivalent training commands below. All three call `experiment.py`, read only `data/prepared/train` and `data/prepared/val`, and save checkpoints under `runs/<variant>/`.

## Inspect the B1 predictions

| Actual class | Predicted melanoma | Predicted non-melanoma |
|---|---:|---:|
| Melanoma | 1,116 | 211 |
| Non-melanoma | 527 | 2,503 |

B1 missed 211 melanomas and flagged 527 non-melanomas. Its melanoma sensitivity was 1,116 / 1,327 = **84.10%**. The models score non-melanoma as class 1, so their class-1 recall of 2,503 / 3,030 = **82.61%** measures specificity for melanoma.

## Verify the results

Run these checks from the repository root with Python 3.12. They use the standard library and require no images or trained weights.

```sh
python audit.py
python -m unittest -v test_splits
```

The audit recalculates accuracy, sensitivity, precision and F1 from the three confusion matrices. ROC AUC comes from the saved reports. Recalculating it requires the original per-image scores, which are unavailable.

## Run a new experiment

[experiment.py](experiment.py) provides a shared workflow that separates validation from final testing. The original results above predate this workflow.

### Set up the environment

Use a Python 3.12 virtual environment. The original checkpoints used Keras 2.15. The shared workflow uses TensorFlow 2.16 with its legacy Keras interface.

```sh
python -m pip install -r requirements.txt
python smoke.py
```

The smoke check builds all three networks with random weights and exercises checkpoint loading, prediction and evaluation on synthetic images.

### Prepare the data

1. Download the [ISIC 2019 training images and ground truth](https://challenge.isic-archive.com/data/) and follow the dataset terms. Match each image to its label by ID. Group confirmed MEL cases under `Melanoma` and other known diagnoses under `Non Melanoma`. Exclude ambiguous or missing labels.
2. Create `data/source/train` for the entire training pool and `data/source/test` for the separate test set, each with both class folders. Keep images of the same patient or lesion together.
3. Save a private `data/source/manifest.csv` with columns `path,patient_id,lesion_id`. Use paths relative to `data/source/`, such as `test/Melanoma/sample.jpg`, and de-identified IDs from the source.

```sh
python prepare.py data/source data/prepared
python check_splits.py data/prepared data/prepared/manifest.csv
```

[Preparation](prepare.py) copies the images into a new directory. It selects 15% of the training pool by patient with seed 42, keeps the remaining 85% for fitting and preserves the entire test set. It stops if the requested group split cannot be formed or the audit fails. Allow space for one extra copy of the dataset.

The [split audit](check_splits.py) checks for repeated patient or lesion IDs across splits, exact duplicate files, missing manifest entries and missing classes. It may miss re-encoded copies.

### Train and evaluate

Use a fresh output directory for each run. The first run downloads ImageNet weights. Select the model using validation data and evaluate it once on the reserved test set.

```sh
python experiment.py train data/prepared B0 runs/B0
python experiment.py train data/prepared B1 runs/B1
python experiment.py train data/prepared B2 runs/B2

# Example if B1 was selected
python experiment.py evaluate runs/B1/best.keras data/prepared/test runs/B1-evaluation
python experiment.py predict runs/B1/best.keras example.jpg
```

Training saves the best validation-AUC checkpoint and per-phase CSV logs. Evaluation writes a classification report, confusion matrix, ROC curve and precision-recall curve. The prediction command prints an uncalibrated research score. Images and weights are excluded from this repository.

<details>
<summary>Check the prediction pipeline with synthetic inputs</summary>

Run `python example.py runs/B1/best.keras` to test the input and output path on two generated patches. These are the recorded results from the original private B1 checkpoint, using a temporary copy with Windows path separators normalized for Linux.

| Synthetic input | Melanoma score | Output label |
|---|---:|---|
| Gray RGB (128, 128, 128) | 0.3974 | Non Melanoma |
| Tan RGB (195, 143, 107) | 0.0398 | Non Melanoma |

These patches contain no lesions. Their scores demonstrate how the software handles inputs and have no diagnostic meaning. New training runs will give different scores.

</details>

## Limitations

- Performance on other datasets is unknown.
- The original split manifest and patient identifiers are unavailable. Patient overlap between the original splits cannot be ruled out.
- Small differences between models may reflect sampling or training variation. This project is for research and education only.
