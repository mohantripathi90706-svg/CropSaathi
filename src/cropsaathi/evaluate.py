"""Test-set evaluation: classification report and confusion matrix."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                 # save pictures without opening a window
import matplotlib.pyplot as plt
import torch
from sklearn.metrics import ConfusionMatrixDisplay, classification_report, confusion_matrix

from configs.config import RESULTS_DIR


def predict(model, loader, device="cpu"):
    """Return true labels and predicted labels for all photos in the loader."""
    model.to(device).eval()
    y_true, y_pred = [], []
    with torch.no_grad():
        for images, labels in loader:
            logits = model(images.to(device))
            y_true += labels.tolist()
            y_pred += logits.argmax(1).tolist()
    return y_true, y_pred


def save_results(y_true, y_pred, class_names, out_dir=RESULTS_DIR):
    """Save the text report and the confusion matrix image."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ids = list(range(len(class_names)))

    report = classification_report(y_true, y_pred, labels=ids, target_names=class_names,
                                   digits=3, zero_division=0)
    (out_dir / "eval_report.txt").write_text(report, encoding="utf-8")

    matrix = confusion_matrix(y_true, y_pred, labels=ids)
    fig, ax = plt.subplots(figsize=(12, 12))
    ConfusionMatrixDisplay(matrix, display_labels=class_names).plot(
        ax=ax, xticks_rotation=90, colorbar=False)
    fig.tight_layout()
    fig.savefig(out_dir / "eval_confusion_matrix.png", dpi=150)
    plt.close(fig)

    return report