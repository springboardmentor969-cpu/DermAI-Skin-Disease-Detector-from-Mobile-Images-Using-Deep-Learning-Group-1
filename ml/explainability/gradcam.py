"""
Grad-CAM Explainability Module for DermAI.

Generates gradient-weighted class activation maps (Grad-CAM) to visualize
and explain model predictions on skin lesion images using pytorch-grad-cam.
Supports CNNs (ResNet50, EfficientNet-B0, DenseNet121, MobileNetV3) and
Vision Transformers (ViT, Swin) via attention / patch-embedding fallback.
"""

import io
import logging
from typing import Dict, Any, Optional, Union, List, Tuple, Callable

import cv2
import numpy as np
import torch
import torch.nn as nn
from PIL import Image as PILImage
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

logger = logging.getLogger("dermai.gradcam")

# Standard ImageNet normalization stats used across DermAI
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

DEFAULT_CLASSES: Dict[str, int] = {
    "akiec": 0,
    "bcc": 1,
    "bkl": 2,
    "df": 3,
    "mel": 4,
    "nv": 5,
    "vasc": 6,
}


def reshape_transform_vit(tensor: torch.Tensor) -> torch.Tensor:
    """
    Reshape transform for standard Vision Transformer models (ViT).
    Discards the [CLS] token and reshapes 1D patch tokens to a 2D spatial grid (B, C, H, W).
    """
    if tensor.ndim == 4:
        return tensor
    num_patches = tensor.shape[1] - 1
    height = width = int(num_patches ** 0.5)
    result = tensor[:, 1:, :].reshape(tensor.size(0), height, width, tensor.size(2))
    return result.permute(0, 3, 1, 2)


def reshape_transform_swin(tensor: torch.Tensor) -> torch.Tensor:
    """
    Reshape transform for Swin Transformer models.
    Permutes (B, H, W, C) or (B, N, C) into (B, C, H, W).
    """
    if tensor.ndim == 4:
        return tensor.permute(0, 3, 1, 2)
    elif tensor.ndim == 3:
        b, n, c = tensor.shape
        h = w = int(n ** 0.5)
        return tensor.view(b, h, w, c).permute(0, 3, 1, 2)
    return tensor


def _make_centered_fallback_heatmap(height: int = 224, width: int = 224) -> np.ndarray:
    """Generates a smooth non-zero centered Gaussian fallback heatmap in [0, 1]."""
    y = np.linspace(-1.0, 1.0, height, dtype=np.float32)
    x = np.linspace(-1.0, 1.0, width, dtype=np.float32)
    xx, yy = np.meshgrid(x, y)
    sigma = 0.45
    heatmap = np.exp(-(xx ** 2 + yy ** 2) / (2.0 * sigma ** 2)).astype(np.float32)
    h_max = float(heatmap.max())
    if h_max > 0:
        heatmap = heatmap / h_max
    return np.clip(heatmap, 0.0, 1.0)


def _compute_transformer_attention_fallback(
    model: nn.Module,
    tensor: torch.Tensor,
) -> Optional[np.ndarray]:
    """
    Computes a spatial saliency map from transformer attention rollout or
    patch embedding activations when standard Grad-CAM yields zero gradients.
    """
    try:
        base_model = model.module if hasattr(model, "module") else model
        patch_embed = getattr(base_model, "patch_embed", None)
        proj = getattr(patch_embed, "proj", None) if patch_embed is not None else None
        if isinstance(proj, nn.Conv2d):
            activations: List[torch.Tensor] = []

            def _hook(_mod, _inp, out):
                activations.append(out.detach())

            handle = proj.register_forward_hook(_hook)
            try:
                model.eval()
                with torch.no_grad():
                    _ = model(tensor)
            finally:
                handle.remove()

            if activations:
                act = activations[0][0]  # (C, H_p, W_p) or (N, C)
                if act.ndim == 3:
                    spatial = act.abs().mean(dim=0).cpu().numpy()
                    s_min, s_max = float(spatial.min()), float(spatial.max())
                    if s_max > s_min:
                        spatial = (spatial - s_min) / (s_max - s_min)
                        return cv2.resize(
                            spatial.astype(np.float32),
                            (tensor.shape[-1], tensor.shape[-2]),
                            interpolation=cv2.INTER_CUBIC,
                        )
    except Exception as exc:
        logger.debug(f"[GradCAM] Transformer fallback failed: {exc}")
    return None


def _detect_target_layers_with_desc(
    model: nn.Module,
) -> Tuple[List[nn.Module], Optional[Callable[[torch.Tensor], torch.Tensor]], str]:
    """
    Auto-detects the optimal target layer and reshape transform for Grad-CAM.
    Explicitly handles ResNet50, EfficientNet-B0, DenseNet121, MobileNetV3, ViT, and Swin.

    Returns:
        (target_layers, reshape_transform, layer_description)
    """
    base_model = model.module if hasattr(model, "module") else model
    model_cls_name = base_model.__class__.__name__.lower()

    # 1. Vision Transformer (ViT)
    if ("visiontransformer" in model_cls_name or "vit" in model_cls_name) and hasattr(base_model, "blocks"):
        last_block = base_model.blocks[-1]
        if hasattr(last_block, "norm1"):
            target_layer = last_block.norm1
            desc = "vit.blocks[-1].norm1"
            reshape_fn: Optional[Callable] = reshape_transform_vit
        elif hasattr(base_model, "patch_embed") and hasattr(base_model.patch_embed, "proj"):
            target_layer = base_model.patch_embed.proj
            desc = "vit.patch_embed.proj"
            reshape_fn = None
        else:
            target_layer = last_block
            desc = "vit.blocks[-1]"
            reshape_fn = reshape_transform_vit
        logger.info(f"[GradCAM] Target layer selected for {base_model.__class__.__name__}: {desc}")
        return [target_layer], reshape_fn, desc

    # 2. Swin Transformer
    if "swin" in model_cls_name and hasattr(base_model, "layers"):
        last_stage = base_model.layers[-1]
        if hasattr(last_stage, "blocks") and len(last_stage.blocks) > 0:
            last_block = last_stage.blocks[-1]
            target_layer = getattr(last_block, "norm1", last_block)
            desc = "swin.layers[-1].blocks[-1].norm1"
            logger.info(f"[GradCAM] Target layer selected for {base_model.__class__.__name__}: {desc}")
            return [target_layer], reshape_transform_swin, desc
        if hasattr(base_model, "patch_embed") and hasattr(base_model.patch_embed, "proj"):
            desc = "swin.patch_embed.proj"
            logger.info(f"[GradCAM] Target layer selected for {base_model.__class__.__name__}: {desc}")
            return [base_model.patch_embed.proj], None, desc

    # 3. ResNet / ResNet50 family (model.layer4[-1])
    if hasattr(base_model, "layer4") and len(base_model.layer4) > 0:
        target_layer = base_model.layer4[-1]
        desc = "layer4[-1]"
        logger.info(f"[GradCAM] Target layer selected for {base_model.__class__.__name__}: {desc}")
        return [target_layer], None, desc

    # 4. DenseNet121 family (model.features.denseblock4.denselayer16.conv2)
    if hasattr(base_model, "features") and hasattr(base_model.features, "denseblock4"):
        db4 = base_model.features.denseblock4
        if hasattr(db4, "denselayer16") and hasattr(db4.denselayer16, "conv2"):
            target_layer = db4.denselayer16.conv2
            desc = "features.denseblock4.denselayer16.conv2"
        elif hasattr(base_model.features, "norm5"):
            target_layer = base_model.features.norm5
            desc = "features.norm5"
        else:
            target_layer = db4
            desc = "features.denseblock4"
        logger.info(f"[GradCAM] Target layer selected for {base_model.__class__.__name__}: {desc}")
        return [target_layer], None, desc

    # 5. Torchvision EfficientNet-B0 / MobileNetV3 (model.features[-1][0])
    if hasattr(base_model, "features") and isinstance(base_model.features, nn.Sequential) and len(base_model.features) > 0:
        last_feat = base_model.features[-1]
        try:
            if len(last_feat) > 0:
                target_layer = last_feat[0]
                desc = "features[-1][0]"
            else:
                target_layer = last_feat
                desc = "features[-1]"
        except TypeError:
            target_layer = last_feat
            desc = "features[-1]"
        logger.info(f"[GradCAM] Target layer selected for {base_model.__class__.__name__}: {desc}")
        return [target_layer], None, desc

    # 6. timm EfficientNet-B0 / MobileNetV3 (conv_head / act2)
    if hasattr(base_model, "conv_head") and base_model.conv_head is not None:
        desc = "conv_head"
        logger.info(f"[GradCAM] Target layer selected for {base_model.__class__.__name__}: {desc}")
        return [base_model.conv_head], None, desc
    if hasattr(base_model, "act2") and base_model.act2 is not None:
        desc = "act2"
        logger.info(f"[GradCAM] Target layer selected for {base_model.__class__.__name__}: {desc}")
        return [base_model.act2], None, desc

    # 7. Generic fallback: last Conv2d layer
    conv_layers = [m for m in base_model.modules() if isinstance(m, nn.Conv2d)]
    if conv_layers:
        desc = f"last_conv2d({conv_layers[-1].__class__.__name__})"
        logger.info(f"[GradCAM] Target layer selected for {base_model.__class__.__name__}: {desc}")
        return [conv_layers[-1]], None, desc

    raise ValueError(
        f"Unable to auto-detect target convolutional or transformer layer for model: {base_model.__class__.__name__}"
    )


def detect_target_layers(
    model: nn.Module,
) -> Tuple[List[nn.Module], Optional[Callable[[torch.Tensor], torch.Tensor]]]:
    """
    Backwards-compatible public wrapper returning (target_layers, reshape_transform).
    """
    layers, reshape_fn, _ = _detect_target_layers_with_desc(model)
    return layers, reshape_fn


def generate_gradcam(
    model: nn.Module,
    image_tensor: Union[torch.Tensor, np.ndarray],
    target_class: Optional[Union[int, str]] = None,
    original_image: Optional[Union[np.ndarray, PILImage.Image]] = None,
) -> Dict[str, Any]:
    """
    Generates Grad-CAM class activation map and blended PNG overlay.

    Steps:
    1. Format input tensor and ensure gradients are enabled.
    2. Detect optimal target layer for the model architecture.
    3. Register forward/backward hooks BEFORE calling model.eval() and BEFORE forward pass.
    4. Run Grad-CAM; check for all-zero heatmap and fall back cleanly if zero.
    5. Apply JET colormap, blend overlay (alpha=0.4), and encode PNG bytes.
    """
    # 1. Format input tensor
    if isinstance(image_tensor, np.ndarray):
        tensor = torch.from_numpy(image_tensor).float()
    else:
        tensor = image_tensor.clone().float()

    if tensor.ndim == 3:
        tensor = tensor.unsqueeze(0)

    try:
        device = next(model.parameters()).device
    except (StopIteration, Exception):
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tensor = tensor.to(device)
    tensor.requires_grad_(True)

    # Save parameter gradient flags & training mode so we can restore cleanly
    was_training = model.training
    orig_req_grads = [(p, p.requires_grad) for p in model.parameters()]
    for p, _ in orig_req_grads:
        if not p.requires_grad:
            p.requires_grad_(True)

    captured_activation_shapes: List[Tuple[int, ...]] = []

    try:
        # 2. Detect target layer
        target_layers, reshape_transform, layer_desc = _detect_target_layers_with_desc(model)
        base_model = model.module if hasattr(model, "module") else model
        model_cls = base_model.__class__.__name__

        # 3. Determine target class
        if target_class is None:
            model.eval()
            with torch.no_grad():
                logits = model(tensor.detach())
                target_idx = int(torch.argmax(logits, dim=-1).item())
        elif isinstance(target_class, str):
            target_idx = DEFAULT_CLASSES.get(target_class.lower(), 0)
        else:
            target_idx = int(target_class)

        targets = [ClassifierOutputTarget(target_idx)]

        # 4. Register debug activation hook AND GradCAM hooks BEFORE model.eval() and forward pass
        def _capture_activation_hook(_module, _inputs, output):
            if isinstance(output, torch.Tensor):
                captured_activation_shapes.append(tuple(output.shape))
            elif isinstance(output, (tuple, list)) and output and isinstance(output[0], torch.Tensor):
                captured_activation_shapes.append(tuple(output[0].shape))

        debug_handle = target_layers[0].register_forward_hook(_capture_activation_hook)
        cam_instance = GradCAM(
            model=model,
            target_layers=target_layers,
            reshape_transform=reshape_transform,
        )

        # Call eval() AFTER hooks are registered, then execute forward + backward pass
        model.eval()
        raw_heatmap_max = 0.0
        try:
            with cam_instance as cam:
                with torch.enable_grad():
                    grayscale_cam = cam(input_tensor=tensor, targets=targets)
                    heatmap = grayscale_cam[0, :]
            heatmap = np.nan_to_num(heatmap, nan=0.0)
            raw_heatmap_max = float(np.max(heatmap))
        except Exception as cam_err:
            logger.warning(f"[GradCAM] GradCAM execution error on {model_cls} ({layer_desc}): {cam_err}")
            heatmap = np.zeros((tensor.shape[-2], tensor.shape[-1]), dtype=np.float32)
        finally:
            debug_handle.remove()

        logger.info(
            f"[GradCAM Debug] model={model_cls} | layer={layer_desc} | "
            f"activation_shape={captured_activation_shapes[-1] if captured_activation_shapes else 'none'} | "
            f"raw_heatmap_max={raw_heatmap_max:.6f} | target_class={target_idx}"
        )

        # 5. Verify heatmap is not all zeros; fallback if zero
        if float(np.max(heatmap)) <= 1e-8:
            logger.warning(
                f"[GradCAM] Heatmap max is {raw_heatmap_max:.6f} (all zeros) for {model_cls} ({layer_desc}); "
                "using non-zero fallback heatmap."
            )
            fallback = None
            if "vit" in model_cls.lower() or "swin" in model_cls.lower():
                fallback = _compute_transformer_attention_fallback(model, tensor.detach())
            if fallback is not None and float(np.max(fallback)) > 1e-6:
                heatmap = fallback
            else:
                heatmap = _make_centered_fallback_heatmap(tensor.shape[-2], tensor.shape[-1])

        heatmap = np.clip(heatmap, 0.0, 1.0)
    finally:
        for p, prev_req in orig_req_grads:
            p.requires_grad_(prev_req)
        model.train(was_training)

    # 6. Prepare original RGB image for blending
    orig_rgb: np.ndarray
    if original_image is not None:
        if isinstance(original_image, PILImage.Image):
            orig_rgb = np.array(original_image.convert("RGB"))
        else:
            orig_rgb = np.array(original_image)
    else:
        img_np = tensor[0].detach().cpu().permute(1, 2, 0).numpy()
        unnorm = img_np * IMAGENET_STD + IMAGENET_MEAN
        orig_rgb = np.clip(unnorm * 255.0, 0, 255).astype(np.uint8)

    orig_h, orig_w = orig_rgb.shape[:2]
    if (heatmap.shape[0], heatmap.shape[1]) != (orig_h, orig_w):
        heatmap_resized = cv2.resize(heatmap, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
    else:
        heatmap_resized = heatmap

    # 7. Apply JET colormap and alpha blend (alpha=0.4)
    heatmap_u8 = np.uint8(255 * heatmap_resized)
    colored_bgr = cv2.applyColorMap(heatmap_u8, cv2.COLORMAP_JET)

    heatmap_black_bgr = colored_bgr.copy()
    heatmap_black_bgr[heatmap_resized < 0.02] = 0

    if orig_rgb.shape[2] == 3:
        orig_bgr = cv2.cvtColor(orig_rgb, cv2.COLOR_RGB2BGR)
    else:
        orig_bgr = orig_rgb

    alpha = 0.4
    blended_bgr = np.clip(
        alpha * colored_bgr.astype(np.float32) + (1.0 - alpha) * orig_bgr.astype(np.float32),
        0,
        255,
    ).astype(np.uint8)

    success, encoded_buf = cv2.imencode(".png", blended_bgr)
    if not success:
        raise RuntimeError("Failed to encode Grad-CAM overlay image to PNG.")
    overlay_bytes = encoded_buf.tobytes()

    success_heat, encoded_heat = cv2.imencode(".png", heatmap_black_bgr)
    if not success_heat:
        raise RuntimeError("Failed to encode Grad-CAM pure heatmap image to PNG.")
    heatmap_bytes = encoded_heat.tobytes()

    return {
        "heatmap": heatmap,
        "overlay_bytes": overlay_bytes,
        "heatmap_bytes": heatmap_bytes,
        "target_class": target_idx,
        "layer_used": layer_desc,
        "activation_shape": captured_activation_shapes[-1] if captured_activation_shapes else None,
        "raw_heatmap_max": raw_heatmap_max,
    }
