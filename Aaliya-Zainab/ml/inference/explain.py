import cv2
import numpy as np
import torch

from predict import CLASSES, _load, _tf, predict


def _target_layer(arch, model):
    if arch.startswith("resnet"):
        return model.layer4[-1]
    if arch.startswith(("efficientnet", "mobilenet")):
        return model.blocks[-1]
    if arch.startswith("convnext"):
        return model.stages[-1]
    return None          # transformers need attention rollout instead


def gradcam_overlay(image_bgr, class_idx=None):
    """Grad-CAM averaged over the CNN members of the ensemble.
    Returns (overlay_bgr, cam in 0..1, class name) or None."""
    models, device, cfg = _load()
    if class_idx is None:
        class_idx = CLASSES.index(predict(image_bgr)["predicted_class"])
    h, w = image_bgr.shape[:2]
    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    x = _tf(image=rgb)["image"].unsqueeze(0).to(device)

    cams = []
    for spec, model in zip(cfg["models"], models):
        layer = _target_layer(spec["arch"], model)
        if layer is None:
            continue
        acts, grads = [], []

        def forward_hook(module, inputs, output):
            acts.append(output.detach())
            output.register_hook(lambda g: grads.append(g.detach()))

        handle = layer.register_forward_hook(forward_hook)
        with torch.enable_grad():
            model.zero_grad()
            out = model(x)
            out[0, class_idx].backward()
        handle.remove()

        weights = grads[0].mean(dim=(2, 3), keepdim=True)
        cam = torch.relu((weights * acts[0]).sum(dim=1))[0].cpu().numpy()
        cam = cam - cam.min()
        cams.append(cam / (cam.max() + 1e-8))

    if not cams:
        return None
    cam = cv2.resize(np.mean(cams, axis=0), (w, h))
    heat = cv2.applyColorMap((cam * 255).astype(np.uint8), cv2.COLORMAP_JET)
    return cv2.addWeighted(image_bgr, 0.55, heat, 0.45, 0), cam, CLASSES[class_idx]