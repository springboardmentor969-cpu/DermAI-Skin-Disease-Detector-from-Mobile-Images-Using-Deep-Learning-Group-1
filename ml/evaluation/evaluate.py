"""Held-out test set evaluation entrypoint for DermAI."""

import argparse
import json
import os
import sys
import time
from pathlib import Path
import torch
from torch.utils.data import DataLoader

from ml.data.dataset import SkinLesionDataset
from ml.data.split import get_class_mapping, load_split
from ml.evaluation.metrics import compute_evaluation_metrics, save_confusion_matrix_plot
from ml.preprocessing.transforms import get_inference_transforms
from ml.training.trainer import build_model


def evaluate_checkpoint(
    checkpoint_path: str = "models/checkpoints/mobilenet_v3_best.pth",
    device_arg: str = "auto",
    batch_size: int = 32
) -> dict:
    """Evaluate a trained model checkpoint on the held-out test split."""
    ckpt_file = Path(checkpoint_path)
    if not ckpt_file.exists():
        print(f"[!] Error: Model checkpoint not found at '{ckpt_file}'. Please train the model first.")
        sys.exit(1)

    # 1. Device selection
    if device_arg == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_arg)

    print("=" * 70)
    print("DermAI Held-Out Test Split Evaluation")
    print(f"Checkpoint: {ckpt_file} | Device: {device}")
    print("=" * 70)

    # 2. Load Checkpoint Metadata & State Dict
    checkpoint = torch.load(ckpt_file, map_location=device, weights_only=False)
    architecture = checkpoint.get("architecture", "mobilenet_v3_large")
    class_mapping = checkpoint.get("class_mapping", get_class_mapping())
    classes = class_mapping["classes"]
    num_classes = len(classes)

    # 3. Build model and load weights
    model = build_model(architecture=architecture, num_classes=num_classes, pretrained=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()

    # 4. Load Test Dataset
    test_df = load_split("test")
    test_transform = get_inference_transforms()
    test_dataset = SkinLesionDataset(
        split_data=test_df,
        transform=test_transform,
        class_to_idx=class_mapping["class_to_idx"]
    )
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=0)

    print(f"[*] Test Set: {len(test_dataset)} images across {num_classes} classes.")

    # 5. Inference loop with latency measurement
    all_targets = []
    all_preds = []
    start_time = time.perf_counter()

    with torch.inference_mode():
        for images, targets, _ in test_loader:
            images = images.to(device)
            outputs = model(images)
            preds = torch.argmax(outputs, dim=1).cpu().tolist()
            all_preds.extend(preds)
            all_targets.extend(targets.tolist())

    total_eval_time = time.perf_counter() - start_time
    avg_latency_ms = (total_eval_time / len(test_dataset)) * 1000

    # 6. Compute evaluation metrics
    results = compute_evaluation_metrics(all_targets, all_preds, classes)
    results["model_architecture"] = architecture
    results["model_version"] = checkpoint.get("model_version", "MobileNetV3-v1")
    results["dataset"] = "HAM10000 Held-Out Test Split (15%)"
    results["total_test_samples"] = len(test_dataset)
    results["avg_inference_latency_ms"] = round(avg_latency_ms, 2)

    # 7. Save reports/metrics/evaluation_metrics.json
    metrics_path = Path("reports/metrics/evaluation_metrics.json")
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    # 8. Save confusion matrix image
    cm_path = Path("reports/figures/confusion_matrix.png")
    save_confusion_matrix_plot(results["confusion_matrix"], classes, cm_path)

    # 9. Terminal summary output
    print("\n" + "=" * 65)
    print("HELD-OUT TEST SET EVALUATION RESULTS")
    print("=" * 65)
    print(f"Overall Accuracy:       {results['overall_accuracy']*100:.2f}%")
    print(f"Balanced Accuracy:      {results['balanced_accuracy']*100:.2f}%")
    print(f"Macro F1-Score:         {results['macro_f1']:.4f}")
    print(f"Weighted F1-Score:      {results['weighted_f1']:.4f}")
    print(f"Mean Latency per Image: {avg_latency_ms:.2f} ms")
    print("\nPer-Class Performance:")
    print(f"{'Class':<8} | {'Precision':<10} | {'Recall':<10} | {'F1-Score':<10} | {'Support':<8}")
    print("-" * 55)
    for c in classes:
        m = results["per_class_metrics"][c]
        print(f"{c:<8} | {m['precision']:<10.4f} | {m['recall']:<10.4f} | {m['f1_score']:<10.4f} | {m['support']:<8d}")
    print("=" * 65)
    print(f"[+] Evaluation JSON saved: {metrics_path}")
    print(f"[+] Confusion matrix figure saved: {cm_path}")

    return results


def main():
    parser = argparse.ArgumentParser(description="Evaluate DermAI Checkpoint on Test Set")
    parser.add_argument("--checkpoint", type=str, default="models/checkpoints/mobilenet_v3_best.pth", help="Checkpoint path")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"], help="Compute device")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size")
    args = parser.parse_args()

    evaluate_checkpoint(
        checkpoint_path=args.checkpoint,
        device_arg=args.device,
        batch_size=args.batch_size
    )


if __name__ == "__main__":
    main()
