"""Recompute melanoma metrics from archived reports without TensorFlow."""
from pathlib import Path
import re

ROOT = Path(__file__).parent / "results"


def summarize(model):
    report = (ROOT / f"{model}.txt").read_text()
    matrix, auc = report.split("Confusion Matrix:")[1].split("ROC AUC:")
    tp, fn, fp, tn = map(int, re.findall(r"\d+", matrix))
    if (tp + fn, fp + tn) != (1327, 3030):
        raise ValueError("Unexpected class support")
    return [(tp+tn)/4357, tp/(tp+fn), tp/(tp+fp), 2*tp/(2*tp+fp+fn), float(auc)]


if __name__ == "__main__":
    print("Model  Accuracy  Sensitivity  Precision  F1  Reported ROC AUC")
    for name in ("B0", "B1", "B2"):
        *rates, auc = summarize(name)
        print(name, *(f"{r:.2%}" for r in rates), auc)
