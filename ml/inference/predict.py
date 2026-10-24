from pathlib import Path

import albumentations as A
import cv2
import numpy as np
import timm
import torch
from albumentations.pytorch import ToTensorV2

CLASSES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
NAMES = {
    "akiec": "Actinic keratosis",
    "bcc": "Basal cell carcinoma",
    "bkl": "Benign keratosis",
    "df": "Dermatofibroma",
    "mel": "Melanoma",
    "nv": "Melanocytic nevus",
    "vasc": "Vascular lesion",
}
WEIGHTS_DIR = Path(__file__).resolve().parents[1] / "training"
MODEL_NAMES = ["resnet50", "efficientnet_b0"]
MODEL_VERSION = "ensemble-resnet50+efficientnet_b0-v1"

# Project protocol (from the val threshold sweep): flag for clinical review
# when P(melanoma) >= 0.15, or the top class is a higher-priority class,
# or the model is not confident.
MEL = CLASSES.index("mel")
MEL_THRESHOLD = 0.15
REVIEW_CLASSES = {"mel", "bcc", "akiec"}
LOW_CONFIDENCE = 0.5

_tf = A.Compose([
    A.Resize(224, 224),
    A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ToTensorV2(),
])
_loaded = None


def _load():
    global _loaded
    if _loaded is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        models = []
        for name in MODEL_NAMES:
            m = timm.create_model(name, pretrained=False, num_classes=len(CLASSES))
            state = torch.load(WEIGHTS_DIR / f"best_{name}.pt",
                               map_location="cpu", weights_only=True)
            m.load_state_dict(state)
            models.append(m.to(device).eval())
        _loaded = (models, device)
    return _loaded


@torch.no_grad()
def predict(image_bgr, top_n=3):
    models, device = _load()
    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    x = _tf(image=rgb)["image"].unsqueeze(0).to(device)
    probs = np.mean([torch.softmax(m(x).float(), 1)[0].cpu().numpy()
                     for m in models], axis=0)

    order = probs.argsort()[::-1]
    pred = CLASSES[order[0]]
    confidence = float(probs[order[0]])
    top = [{"class": CLASSES[i], "name": NAMES[CLASSES[i]],
            "prob": round(float(probs[i]), 4)} for i in order[:top_n]]

    review = (probs[MEL] >= MEL_THRESHOLD or pred in REVIEW_CLASSES
              or confidence < LOW_CONFIDENCE)
    risk = "Requires clinical review" if review else "Lower priority"
    return {"predicted_class": pred, "predicted_name": NAMES[pred],
            "confidence": round(confidence, 4), "top_n": top,
            "risk_category": risk, "model_version": MODEL_VERSION}