import argparse

import numpy as np
import timm
import torch
from sklearn.metrics import balanced_accuracy_score, f1_score
from torch.utils.data import DataLoader

from dataset import HAM10000Dataset, CLASSES
from evaluate import predict
from train import get_transforms

MEL = CLASSES.index("mel")


def get_probs(name, split, device):
    _, eval_tf = get_transforms(224)
    ds = HAM10000Dataset(f"../data/{split}.csv", "../data/ham10000", eval_tf)
    loader = DataLoader(ds, batch_size=32, shuffle=False, num_workers=2)
    model = timm.create_model(name, pretrained=False,
                              num_classes=len(CLASSES)).to(device)
    model.load_state_dict(torch.load(f"best_{name}.pt", map_location=device,
                                     weights_only=True))
    return predict(model, loader, device)


def predict_with_threshold(probs, t):
    """Call it melanoma if P(mel) >= t, otherwise take the argmax."""
    preds = probs.argmax(1)
    preds[probs[:, MEL] >= t] = MEL
    return preds


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--models", nargs="+", default=["resnet50", "efficientnet_b0"])
    p.add_argument("--split", default="val", choices=["val", "test"])
    args = p.parse_args()

    device = "cuda"
    all_probs = []
    for name in args.models:
        probs, labels = get_probs(name, args.split, device)
        all_probs.append(probs)
    ens = np.mean(all_probs, axis=0)          # average the softmax outputs

    print(f"\n== ensemble of {args.models} on {args.split} ==")
    print("macro F1 (argmax):", round(f1_score(labels, ens.argmax(1), average="macro"), 4))
    print()
    print("threshold  mel_sens  mel_prec  false_alarms  macroF1  balAcc")
    for t in [0.5, 0.4, 0.3, 0.25, 0.2, 0.15, 0.1]:
        preds = predict_with_threshold(ens.copy(), t)
        tp = ((preds == MEL) & (labels == MEL)).sum()
        fp = ((preds == MEL) & (labels != MEL)).sum()
        fn = ((preds != MEL) & (labels == MEL)).sum()
        sens = tp / (tp + fn)
        prec = tp / max(tp + fp, 1)
        f1 = f1_score(labels, preds, average="macro")
        bacc = balanced_accuracy_score(labels, preds)
        print(f"{t:9.2f}  {sens:8.3f}  {prec:8.3f}  {fp:12d}  {f1:7.3f}  {bacc:6.3f}")


if __name__ == "__main__":
    main()