"""Compare all trained models on the VALIDATION set and save tables to docs/."""
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             confusion_matrix, f1_score, matthews_corrcoef,
                             roc_auc_score)

from dataset import CLASSES
from threshold_tune import MEL, get_probs

SPLIT = "val"
DEVICE = "cuda"
NAMES = ["resnet50", "efficientnet_b0", "mobilenetv3_large_100"]
ENSEMBLE = "ensemble (resnet50 + efficientnet_b0)"


def to_md(df):
    cols = [df.index.name or ""] + list(df.columns)
    lines = ["| " + " | ".join(cols) + " |",
             "|" + "|".join(["---"] * len(cols)) + "|"]
    for idx, row in df.iterrows():
        lines.append("| " + " | ".join([str(idx)] + [str(v) for v in row]) + " |")
    return "\n".join(lines)


def main():
    probs = {}
    labels = None
    for n in NAMES:
        p, labels = get_probs(n, SPLIT, DEVICE)
        probs[n] = p
    probs[ENSEMBLE] = np.mean([probs["resnet50"], probs["efficientnet_b0"]], axis=0)

    rows, per_class = [], {}
    for name, p in probs.items():
        pred = p.argmax(1)
        cm = confusion_matrix(labels, pred, labels=list(range(len(CLASSES))))
        tp = cm[MEL, MEL]
        fn = cm[MEL].sum() - tp
        fp = cm[:, MEL].sum() - tp
        tn = cm.sum() - tp - fn - fp
        rows.append({
            "model": name,
            "accuracy": accuracy_score(labels, pred),
            "balanced_acc": balanced_accuracy_score(labels, pred),
            "macro_f1": f1_score(labels, pred, average="macro"),
            "mcc": matthews_corrcoef(labels, pred),
            "macro_auc_ovr": roc_auc_score(labels, p, multi_class="ovr"),
            "mel_sensitivity": tp / (tp + fn),
            "mel_specificity": tn / (tn + fp),
            "mel_precision": tp / max(tp + fp, 1),
        })
        per_class[name] = {c: cm[i, i] / cm[i].sum() for i, c in enumerate(CLASSES)}

    summary = pd.DataFrame(rows).set_index("model").round(3)
    recall = pd.DataFrame(per_class).T.round(3)
    recall.index.name = "model"

    summary.to_csv("../../docs/model_comparison_val.csv")
    recall.to_csv("../../docs/per_class_recall_val.csv")

    with open("../../docs/model_comparison_val.md", "w") as f:
        f.write("# Model comparison (validation set, 1431 images)\n\n")
        f.write(to_md(summary) + "\n\n## Per-class recall\n\n")
        f.write(to_md(recall) + "\n\n")
        f.write("Test set not used. Selection rule: highest macro F1 on validation, "
                "with melanoma sensitivity reported alongside.\n")

    print(summary.to_string())
    print()
    print(recall.to_string())
    print("\nsaved docs/model_comparison_val.md, .csv and per_class_recall_val.csv")


if __name__ == "__main__":
    main()