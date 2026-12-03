import json
from pathlib import Path
import time
import albumentations as A
import cv2
import numpy as np
import timm
import torch
from albumentations.pytorch import ToTensorV2

CLASSES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
NAMES = {
    "akiec": "Actinic keratosis", "bcc": "Basal cell carcinoma",
    "bkl": "Benign keratosis", "df": "Dermatofibroma", "mel": "Melanoma",
    "nv": "Melanocytic nevus", "vasc": "Vascular lesion",
}
MEL = CLASSES.index("mel")
HERE = Path(__file__).resolve().parent
WEIGHTS_DIR = HERE.parent / "training"

DEFAULT_CFG = {
    "version": "v3.0",
    "models": [
        {"name": "resnet50", "arch": "resnet50", "ckpt": "best_resnet50.pt"},
        {"name": "efficientnet_b0", "arch": "efficientnet_b0",
         "ckpt": "best_efficientnet_b0.pt"},
    ],
    "temperature": 1.0, "low_confidence": 0.5, "mel_threshold": 0.15,
    "malignant": ["mel", "bcc"], "premalignant": ["akiec"],
}

_tf = A.Compose([
    A.Resize(224, 224),
    A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ToTensorV2(),
])
_loaded = None


def load_config():
    cfg = dict(DEFAULT_CFG)
    path = HERE / "model_config.json"
    if path.exists():
        cfg.update(json.loads(path.read_text()))
    return cfg


def _load():
    global _loaded
    if _loaded is None:
        cfg = load_config()
        device = "cuda" if torch.cuda.is_available() else "cpu"
        models = []
        for spec in cfg["models"]:
            m = timm.create_model(spec["arch"], pretrained=False, num_classes=len(CLASSES))
            state = torch.load(WEIGHTS_DIR / spec["ckpt"], map_location="cpu",
                               weights_only=True)
            m.load_state_dict(state)
            models.append(m.to(device).eval())
        _loaded = (models, device, cfg)
    return _loaded


def scale(p, T):
    z = np.log(np.clip(p, 1e-12, 1.0)) / T
    z -= z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def assess_risk(probs, cfg):
    order = probs.argsort()[::-1]
    top, conf, mel = CLASSES[order[0]], float(probs[order[0]]), float(probs[MEL])
    low, thr = cfg["low_confidence"], cfg["mel_threshold"]
    if conf < low:
        return "Requires clinical review", [
            f"The system is not confident in this result ({conf * 100:.0f}% is below "
            f"{low * 100:.0f}%, the level under which validation accuracy was below 60%)."]
    if top in cfg["malignant"]:
        return "High risk", [
            f"The most likely condition ({NAMES[top]}) is in the malignant group of the "
            "dataset's own labels."]
    if mel >= thr:
        return "Requires clinical review", [
            f"Melanoma probability is {mel * 100:.0f}%, at or above the "
            f"{thr * 100:.0f}% screening threshold chosen on validation data."]
    if top in cfg["premalignant"]:
        return "Moderate risk", [
            f"The most likely condition ({NAMES[top]}) is in the pre-malignant group of "
            "the dataset's own labels."]
    return "Low risk", [
        "The most likely condition is in the benign group and no screening trigger fired."]


@torch.no_grad()
def predict(image_bgr, top_n=3):
    start_time = time.perf_counter()

    models, device, cfg = _load()
    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    x = _tf(image=rgb)["image"].unsqueeze(0).to(device)
    probs = np.mean([torch.softmax(m(x).float(), 1)[0].cpu().numpy() for m in models],
                    axis=0)
    probs = scale(probs[None], cfg["temperature"])[0]

    order = probs.argsort()[::-1]
    pred = CLASSES[order[0]]
    risk, reasons = assess_risk(probs, cfg)
    top = [{"class": CLASSES[i], "name": NAMES[CLASSES[i]],
            "prob": round(float(probs[i]), 4)} for i in order[:top_n]]
    names = "+".join(s["name"] for s in cfg["models"])
    inference_time = time.perf_counter() - start_time
    print(f"Inference time: {inference_time:.3f} seconds", flush=True)
    return {"predicted_class": pred, "predicted_name": NAMES[pred],
            "confidence": round(float(probs[order[0]]), 4), "top_n": top,
            "risk_category": risk, "risk_reasons": reasons,
            "model_version": f"ensemble-{names}-{cfg['version']}"}
