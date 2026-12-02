"""Evaluation metrics computation and visualization utilities for DermAI."""

import json
from pathlib import Path
from typing import Dict, List, Optional
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support
)

try:
    import matplotlib.pyplot as plt
    import seaborn as sns
except ImportError:
    plt = None
    sns = None


def compute_evaluation_metrics(
    y_true: List[int],
    y_pred: List[int],
    classes: List[str]
) -> Dict:
    """Compute comprehensive classification metrics on held-out test split."""
    acc = float(accuracy_score(y_true, y_pred))
    bal_acc = float(balanced_accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))

    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(classes)))).tolist()

    precisions, recalls, f1s, supports = precision_recall_fscore_support(
        y_true, y_pred, labels=list(range(len(classes))), zero_division=0
    )

    per_class_metrics = {}
    for idx, cls_name in enumerate(classes):
        per_class_metrics[cls_name] = {
            "precision": round(float(precisions[idx]), 4),
            "recall": round(float(recalls[idx]), 4),
            "f1_score": round(float(f1s[idx]), 4),
            "support": int(supports[idx])
        }

    return {
        "overall_accuracy": round(acc, 4),
        "balanced_accuracy": round(bal_acc, 4),
        "macro_f1": round(macro_f1, 4),
        "weighted_f1": round(weighted_f1, 4),
        "confusion_matrix": cm,
        "classes": classes,
        "per_class_metrics": per_class_metrics
    }


def save_confusion_matrix_plot(cm: List[List[int]], classes: List[str], output_path: Path):
    """Plot and save confusion matrix heatmap."""
    if plt is None:
        print("[!] Matplotlib not installed; skipping plot generation.")
        return

    output_path.parent.mkdir(parents=True, exist_ok=True)
    cm_arr = np.array(cm)

    fig, ax = plt.subplots(figsize=(8, 6.5))
    if sns is not None:
        sns.heatmap(
            cm_arr,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=classes,
            yticklabels=classes,
            cbar=True,
            ax=ax
        )
    else:
        im = ax.imshow(cm_arr, interpolation="nearest", cmap="Blues")
        plt.colorbar(im)
        for i in range(len(classes)):
            for j in range(len(classes)):
                ax.text(j, i, str(cm_arr[i, j]), ha="center", va="center", color="black")
        ax.set_xticks(range(len(classes)))
        ax.set_yticks(range(len(classes)))
        ax.set_xticklabels(classes)
        ax.set_yticklabels(classes)

    ax.set_title("DermAI Confusion Matrix (Held-out Test Split)", fontsize=13, pad=12)
    ax.set_xlabel("Predicted Diagnostic Class", fontsize=11)
    ax.set_ylabel("True Ground Truth Class", fontsize=11)
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()
    print(f"[+] Confusion matrix figure saved to: {output_path}")
