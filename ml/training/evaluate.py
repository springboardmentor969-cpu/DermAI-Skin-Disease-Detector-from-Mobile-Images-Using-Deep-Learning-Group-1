import argparse

import numpy as np
import pandas as pd
import timm
import torch
from sklearn.metrics import (balanced_accuracy_score, classification_report,
                             confusion_matrix, f1_score, matthews_corrcoef,
                             roc_auc_score)
from torch.utils.data import DataLoader

from dataset import HAM10000Dataset, CLASSES
from train import get_transforms


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    probs, labels = [], []
    for x, y in loader:
        with torch.autocast(device_type="cuda"):
            out = model(x.to(device))
        probs.append(torch.softmax(out.float(), 1).cpu().numpy())
        labels.append(y.numpy())
    return np.concatenate(probs), np.concatenate(labels)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="resnet50")
    p.add_argument("--split", default="val", choices=["val", "test"])
    p.add_argument("--size", type=int, default=224)
    args = p.parse_args()

    device = "cuda"
    _, eval_tf = get_transforms(args.size)
    ds = HAM10000Dataset(f"../data/{args.split}.csv", "../data/ham10000", eval_tf)
    loader = DataLoader(ds, batch_size=32, shuffle=False, num_workers=2)

    model = timm.create_model(args.model, pretrained=False,
                              num_classes=len(CLASSES)).to(device)
    model.load_state_dict(torch.load(f"best_{args.model}.pt", map_location=device))

    probs, labels = predict(model, loader, device)
    preds = probs.argmax(1)

    print(f"\n== {args.model} on {args.split} ==")
    print("macro F1      :", round(f1_score(labels, preds, average="macro"), 4))
    print("balanced acc  :", round(balanced_accuracy_score(labels, preds), 4))
    print("MCC           :", round(matthews_corrcoef(labels, preds), 4))
    print("macro OvR AUC :", round(roc_auc_score(labels, probs, multi_class="ovr"), 4))
    print()
    print(classification_report(labels, preds, target_names=CLASSES, digits=3))

    cm = confusion_matrix(labels, preds)
    print(pd.DataFrame(cm, index=CLASSES, columns=CLASSES))

    mel = CLASSES.index("mel")
    mel_recall = cm[mel, mel] / cm[mel].sum()
    print(f"\nmelanoma sensitivity: {mel_recall:.3f}")


if __name__ == "__main__":
    main()