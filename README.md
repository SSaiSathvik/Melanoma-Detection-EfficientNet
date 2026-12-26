# Melanoma Detection with EfficientNet

[![Verification](https://github.com/SSaiSathvik/Melanoma-Detection-EfficientNet/actions/workflows/check.yml/badge.svg)](https://github.com/SSaiSathvik/Melanoma-Detection-EfficientNet/actions/workflows/check.yml) ![Stack](https://img.shields.io/badge/Python-TensorFlow%20%C2%B7%20Keras-494484) [![View results](https://img.shields.io/badge/View%20results-166564)](#reported-test-results)

For my final-year project, I compared EfficientNet-B0, B1 and B2 for melanoma classification on ISIC 2019 dermoscopic images. I fine-tuned EfficientNet-B1 using data augmentation and class weights.

**EfficientNet-B1 achieved 83.06% accuracy and 84.10% melanoma sensitivity** across 4,357 test images. It detected **1,116 of 1,327 melanomas** and correctly classified 3,619 images overall.

## Reported test results

| Model | Input size | Accuracy | Sensitivity | Melanomas missed | False positives | ROC AUC |
|---|---:|---:|---:|---:|---:|---:|
| [EfficientNet-B0](results/B0.txt) | 224 × 224 | 82.86% | 84.33% | 208 | 539 | 0.9118 |
| [EfficientNet-B1](results/B1.txt) | 240 × 240 | **83.06%** | 84.10% | 211 | **527** | **0.9137** |
| [EfficientNet-B2](results/B2.txt) | 260 × 260 | 82.17% | **84.93%** | **200** | 577 | 0.9126 |

B2 detected 11 more melanomas than B1 but produced 50 more false positives. Each model name links to its classification report and confusion matrix. Sensitivity measures the share of melanomas detected at a threshold of 0.5.

**Evaluation note.** The [archived scripts](https://github.com/SSaiSathvik/Melanoma-Detection-EfficientNet/tree/48372b73babc42347eb512c50974ae37a1888a1e/models) use the same data for checkpoint selection and evaluation. The original split manifest is unavailable, so the independence of these test results cannot be verified.

## Training pipeline

The [data preparation script](prepare.py) groups images by patient before splitting the training pool. It reserves 15% of the 14,439 training images for validation and keeps the separate test folder intact.

| Dataset | Images | Purpose |
|---|---:|---|
| Training · 85% | 12,273 | Learn model weights |
| Validation · 15% | 2,166 | Select checkpoints, adjust the learning rate and stop training early |
| Test | 4,357 | Evaluate the selected checkpoint once |

Each model starts with an ImageNet-pretrained backbone. The [trainer](experiment.py) fits the classification head for five epochs, then fine-tunes the network for up to 15 more. Balanced class weights account for the smaller number of melanoma images.

### EfficientNet-B1 learning curves

![EfficientNet-B1 training and validation AUC and loss over 17 epochs](results/B1.svg)

EfficientNet-B1 reached a **peak validation ROC AUC of 0.9137** at epoch 11. Training AUC continued to rise while validation loss increased, a sign of overfitting.

[View B0 training log](results/B0.csv) · [View B1 training log](results/B1.csv)

## Verify the numbers

With Python 3.12, run these commands from the repository root. No images or model weights are required.

```sh
python audit.py
python -m unittest -v test_splits
```

The [audit](audit.py) calculates accuracy, sensitivity, precision and F1 from the saved confusion matrices. It reads ROC AUC from the reports because recalculating it requires the individual prediction scores.

## Run the project

<details>
<summary><strong>Install dependencies and check the models</strong></summary>

Use a Python 3.12 virtual environment. The current trainer applies class weights and expects any augmentation to be handled separately on training images only.

```sh
python -m pip install -r requirements.txt
python smoke.py
```

The smoke test builds all three models with random weights and checks prediction and evaluation using synthetic images.

</details>

<details>
<summary><strong>Prepare the ISIC 2019 images</strong></summary>

1. Download the [ISIC 2019 images and labels](https://challenge.isic-archive.com/data/) under the dataset terms. Match diagnoses to images by ID.
2. Create `data/source/train` and `data/source/test`. In each folder, place confirmed melanoma images in `Melanoma` and other known diagnoses in `Non Melanoma`.
3. Create `data/source/manifest.csv` with columns `path,patient_id,lesion_id`. Use de-identified IDs and paths relative to `data/source`, such as `train/Melanoma/sample.jpg`.

```sh
python prepare.py data/source data/prepared
python check_splits.py data/prepared data/prepared/manifest.csv
```

Preparation copies the images into a new directory. The [split checks](check_splits.py) reject patient or lesion overlap across splits, identical files across splits and missing manifest entries.

</details>

<details>
<summary><strong>Train, evaluate and predict</strong></summary>

Use a new output directory for each run. The first training run downloads ImageNet weights.

```sh
python experiment.py train data/prepared B0 runs/B0
python experiment.py train data/prepared B1 runs/B1
python experiment.py train data/prepared B2 runs/B2
```

Choose the model using validation AUC. If B1 wins, evaluate its saved checkpoint and run a prediction on your own image with the following commands.

```sh
python experiment.py evaluate runs/B1/best.keras data/prepared/test runs/B1-evaluation
python experiment.py predict runs/B1/best.keras example.jpg
```

Evaluation saves the classification report, confusion matrix, ROC curve and precision–recall curve. The repository excludes the dataset and trained weights.

</details>

## Related publication

[Advancements in Skin Cancer Detection: A Critical Study](https://doi.org/10.38124/ijisrt/26feb510) · IJISRT, February 2026

This project is for research and education only. Its predictions should not guide clinical decisions.
