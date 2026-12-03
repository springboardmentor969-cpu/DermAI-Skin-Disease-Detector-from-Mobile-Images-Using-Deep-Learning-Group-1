"""Evaluate every trained model and every ensemble on VALIDATION, then select the best.
Run from ml/training:  python compare_all.py"""
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
import timm
import torch
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             confusion_matrix, f1_score, matthews_corrcoef,
                             roc_auc_score)
from torch.utils.data import DataLoader

from dataset import CLASSES, HAM10000Dataset
from evaluate import predict
from train import get_transforms

MEL = CLASSES.index("mel")
DEVICE = "cuda"
CONFIG = Path("../inference/model_config.json")
CANDIDATES = {   # label -> (timm architecture, checkpoint file)
    "resnet50": ("resnet50", "best_resnet50.pt"),
    "efficientnet_b0": ("efficientnet_b0", "best_efficientnet_b0.pt"),
    "mobilenetv3": ("mobilenetv3_large_100", "best_mobilenetv3_large_100.pt"),
    "convnext_tiny": ("convnext_tiny", "best_convnext_tiny.pt"),
    "deit_small": ("deit_small_patch16_224", "best_deit_small_patch16_224.pt"),
    "efficientnet_b0_hp": ("efficientnet_b0", "best_efficientnet_b0_hp.pt"),
}


def get_probs(arch, ckpt):
    _, tf = get_transforms(224)
    ds = HAM10000Dataset("../data/val.csv", "../data/ham10000", tf)
    loader = DataLoader(ds, batch_size=32, shuffle=False, num_workers=2)
    model = timm.create_model(arch, pretrained=False, num_classes=len(CLASSES)).to(DEVICE)
    model.load_state_dict(torch.load(ckpt, map_location=DEVICE, weights_only=True))
    return predict(model, loader, DEVICE)


def metrics(labels, p):
    pred = p.argmax(1)
    cm = confusion_matrix(labels, pred, labels=list(range(len(CLASSES))))
    tp = cm[MEL, MEL]
    fn = cm[MEL].sum() - tp
    fp = cm[:, MEL].sum() - tp
    return {
        "accuracy": accuracy_score(labels, pred),
        "balanced_acc": balanced_accuracy_score(labels, pred),
        "macro_f1": f1_score(labels, pred, average="macro"),
        "mcc": matthews_corrcoef(labels, pred),
        "macro_auc": roc_auc_score(labels, p, multi_class="ovr"),
        "mel_sensitivity": tp / (tp + fn),
        "mel_precision": tp / max(tp + fp, 1),
    }


def recall_row(labels, p):
    cm = confusion_matrix(labels, p.argmax(1), labels=list(range(len(CLASSES))))
    return {c: round(cm[i, i] / cm[i].sum(), 3) for i, c in enumerate(CLASSES)}


def main():
    probs, labels = {}, None
    for name, (arch, ckpt) in CANDIDATES.items():
        if not Path(ckpt).exists():
            print("skipping (no checkpoint):", name)
            continue
        print("evaluating", name)
        probs[name], labels = get_probs(arch, ckpt)

    rows = [{"model": n, "members": 1, **metrics(labels, p)} for n, p in probs.items()]
    names = list(probs)
    for k in range(2, min(4, len(names)) + 1):
        for combo in itertools.combinations(names, k):
            p = np.mean([probs[n] for n in combo], axis=0)
            rows.append({"model": "+".join(combo), "members": k, **metrics(labels, p)})

    table = (pd.DataFrame(rows).sort_values(["macro_f1", "mel_sensitivity"],
                                            ascending=False).round(3))
    best = table.iloc[0]
    members = best["model"].split("+")

    table.to_csv("../../docs/ensemble_search_val.csv", index=False)
    table.head(15).to_csv("../../docs/model_comparison_val.csv", index=False)
    per_class = {n: recall_row(labels, probs[n]) for n in names}
    per_class["BEST: " + best["model"]] = recall_row(
        labels, np.mean([probs[n] for n in members], axis=0))
    pc = pd.DataFrame(per_class).T
    pc.index.name = "model"
    pc.to_csv("../../docs/per_class_recall_val.csv")
    np.savez("val_probs.npz", labels=labels, **probs)

    cfg = json.loads(CONFIG.read_text()) if CONFIG.exists() else {}
    cfg["version"] = "v3.0"
    cfg["models"] = [{"name": n, "arch": CANDIDATES[n][0], "ckpt": CANDIDATES[n][1]}
                     for n in members]
    CONFIG.write_text(json.dumps(cfg, indent=2))

    print(table.head(12).to_string(index=False))
    print("\nBEST by validation macro F1:", best["model"])
    print("Saved docs/ensemble_search_val.csv, model_comparison_val.csv, per_class_recall_val.csv")
    print("Wrote", CONFIG)


if __name__ == "__main__":
    main()