"""Evaluation metrics and confusion-matrix visualization helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from .config import LABEL_LIST


def compute_metrics(
    labels_true: Sequence[int],
    labels_pred: Sequence[int],
) -> Dict[str, float]:
    """Compute Accuracy, Macro/Weighted F1, Precision, and Recall."""
    return {
        "accuracy": float(accuracy_score(labels_true, labels_pred)),
        "macro_f1": float(f1_score(labels_true, labels_pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(labels_true, labels_pred, average="weighted", zero_division=0)),
        "macro_precision": float(precision_score(labels_true, labels_pred, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(labels_true, labels_pred, average="macro", zero_division=0)),
        "weighted_precision": float(precision_score(labels_true, labels_pred, average="weighted", zero_division=0)),
        "weighted_recall": float(recall_score(labels_true, labels_pred, average="weighted", zero_division=0)),
    }


def format_classification_report(
    labels_true: Sequence[int],
    labels_pred: Sequence[int],
    label_names: Sequence[str] = LABEL_LIST,
) -> str:
    """Return a formatted per-class scikit-learn classification report."""
    return classification_report(
        labels_true,
        labels_pred,
        labels=list(range(len(label_names))),
        target_names=list(label_names),
        zero_division=0,
    )


def save_confusion_matrix(
    labels_true: Sequence[int],
    labels_pred: Sequence[int],
    output_path: Path,
    title: str = "UIT-VSMEC Confusion Matrix",
    label_names: Sequence[str] = LABEL_LIST,
) -> Path:
    """Render and save a confusion matrix heatmap PNG."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    cm = confusion_matrix(labels_true, labels_pred, labels=list(range(len(label_names))))
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=label_names,
        yticklabels=label_names,
        ax=ax,
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out
