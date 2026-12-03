"""Temperature scaling, calibration error and risk thresholds, all fitted on VALIDATION.
Run after compare_all.py:  python calibrate.py"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from dataset import CLASSES

CONFIG = Path("../inference/model_config.json")
MEL = CLASSES.index("mel")


def scale(p, T):
    z = np.log(np.clip(p, 1e-12, 1.0)) / T
    z -= z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def ece(conf, correct, bins=10):
    edges = np.linspace(0, 1, bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            total += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return total


def reliability(conf, correct, bins=10):
    edges = np.linspace(0, 1, bins + 1)
    xs, ys = [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.sum() >= 5:
            xs.append(conf[m].mean())
            ys.append(correct[m].mean())
    return xs, ys


def main():
    cfg = json.loads(CONFIG.read_text())
    data = np.load("val_probs.npz")
    labels = data["labels"]
    p = np.mean([data[m["name"]] for m in cfg["models"]], axis=0)

    # 1. temperature scaling: choose T that minimises validation log-loss
    grid = np.arange(0.5, 4.01, 0.05)
    nll = [-np.mean(np.log(scale(p, T)[np.arange(len(labels)), labels] + 1e-12)) for T in grid]
    T = float(grid[int(np.argmin(nll))])
    pc = scale(p, T)

    def stats(q):
        conf, pred = q.max(1), q.argmax(1)
        correct = (pred == labels).astype(float)
        return conf, correct, ece(conf, correct)

    conf0, cor0, ece0 = stats(p)
    conf1, cor1, ece1 = stats(pc)

    plt.figure(figsize=(5, 5))
    plt.plot([0, 1], [0, 1], "k--", label="perfect")
    x0, y0 = reliability(conf0, cor0)
    x1, y1 = reliability(conf1, cor1)
    plt.plot(x0, y0, "o-", label=f"before (ECE {ece0:.3f})")
    plt.plot(x1, y1, "o-", label=f"after T={T:.2f} (ECE {ece1:.3f})")
    plt.xlabel("confidence")
    plt.ylabel("accuracy")
    plt.legend()
    plt.title("Reliability diagram (validation)")
    plt.tight_layout()
    plt.savefig("../../docs/reliability_diagram.png", dpi=150)

    # 2. low-confidence level: largest c where predictions below c are right < 60% of the time
    low = 0.5
    for c in np.arange(0.30, 0.96, 0.01):
        m = conf1 < c
        if m.sum() >= 30 and cor1[m].mean() < 0.60:
            low = float(round(c, 2))

    # 3. melanoma threshold: largest t that still gives validation sensitivity >= 0.80
    rows, mel_t = [], 0.05
    for t in np.arange(0.05, 0.61, 0.01):
        pred = pc.argmax(1)
        pred[pc[:, MEL] >= t] = MEL
        tp = ((pred == MEL) & (labels == MEL)).sum()
        fn = ((pred != MEL) & (labels == MEL)).sum()
        fp = ((pred == MEL) & (labels != MEL)).sum()
        sens = tp / (tp + fn)
        rows.append((round(float(t), 2), round(float(sens), 3), int(fp)))
        if sens >= 0.80:
            mel_t = float(round(t, 2))

    cfg.update({"temperature": round(T, 2), "low_confidence": low,
                "mel_threshold": mel_t,
                "malignant": ["mel", "bcc"], "premalignant": ["akiec"],
                "calibration": {"ece_before": round(float(ece0), 4),
                                "ece_after": round(float(ece1), 4)}})
    CONFIG.write_text(json.dumps(cfg, indent=2))

    report = [f"Ensemble: {[m['name'] for m in cfg['models']]}",
              f"Temperature T = {T:.2f}",
              f"ECE before = {ece0:.4f}, after = {ece1:.4f}",
              f"Low-confidence level = {low}  (validation predictions below it are right < 60% of the time)",
              f"Melanoma threshold = {mel_t}  (largest value with validation sensitivity >= 0.80)",
              "", "threshold  sensitivity  false_alarms"]
    report += [f"{t:9.2f}  {s:11.3f}  {fa:12d}" for t, s, fa in rows[::5]]
    Path("../../docs/calibration_val.txt").write_text("\n".join(report))
    print("\n".join(report))
    print("\nWrote", CONFIG, "and docs/reliability_diagram.png")


if __name__ == "__main__":
    main()