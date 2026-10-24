import argparse
import time

import albumentations as A

import numpy as np
import timm
import torch
import torch.nn as nn
from albumentations.pytorch import ToTensorV2
from sklearn.metrics import balanced_accuracy_score, f1_score
from torch.utils.data import DataLoader

from dataset import HAM10000Dataset, CLASSES

MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def get_transforms(size):
    train_tf = A.Compose([
        A.Resize(size, size),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.Rotate(limit=30, p=0.7),
        A.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.02, p=0.7),
        A.Normalize(mean=MEAN, std=STD),
        ToTensorV2(),
    ])
    eval_tf = A.Compose([
        A.Resize(size, size),
        A.Normalize(mean=MEAN, std=STD),
        ToTensorV2(),
    ])
    return train_tf, eval_tf


def class_weights(csv_path, device):
    import pandas as pd
    counts = pd.read_csv(csv_path)["dx"].value_counts()
    counts = np.array([counts[c] for c in CLASSES], dtype=np.float32)
    w = counts.sum() / (len(CLASSES) * counts)   # inverse frequency
    return torch.tensor(w, device=device)


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    preds, labels = [], []
    for x, y in loader:
        x = x.to(device)
        with torch.autocast(device_type="cuda"):
            out = model(x)
        preds.extend(out.argmax(1).cpu().numpy())
        labels.extend(y.numpy())
    return (
        f1_score(labels, preds, average="macro"),
        balanced_accuracy_score(labels, preds),
    )


def main():
    import mlflow
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="resnet50")
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--size", type=int, default=224)
    args = p.parse_args()

    device = "cuda"
    train_tf, eval_tf = get_transforms(args.size)
    root = "../data/ham10000"
    train_ds = HAM10000Dataset("../data/train.csv", root, train_tf)
    val_ds = HAM10000Dataset("../data/val.csv", root, eval_tf)
    train_loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True,
                              num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch, shuffle=False,
                            num_workers=4, pin_memory=True)

    model = timm.create_model(args.model, pretrained=True,
                              num_classes=len(CLASSES)).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights("../data/train.csv", device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = torch.cuda.amp.GradScaler()

    mlflow.set_experiment("dermai-baselines")
    with mlflow.start_run(run_name=args.model):
        mlflow.log_params(vars(args))
        best_f1 = 0.0
        for epoch in range(args.epochs):
            model.train()
            t0, total_loss = time.time(), 0.0
            for x, y in train_loader:
                x, y = x.to(device), y.to(device)
                optimizer.zero_grad()
                with torch.autocast(device_type="cuda"):
                    loss = criterion(model(x), y)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                total_loss += loss.item()
            scheduler.step()

            f1, bacc = evaluate(model, val_loader, device)
            avg = total_loss / len(train_loader)
            print(f"epoch {epoch+1}/{args.epochs} loss {avg:.4f} "
                  f"val macroF1 {f1:.4f} balAcc {bacc:.4f} ({time.time()-t0:.0f}s)")
            mlflow.log_metrics({"train_loss": avg, "val_macro_f1": f1,
                                "val_bal_acc": bacc}, step=epoch)

            if f1 > best_f1:
                best_f1 = f1
                torch.save(model.state_dict(), f"best_{args.model}.pt")
        mlflow.log_metric("best_val_macro_f1", best_f1)


if __name__ == "__main__":
    main()