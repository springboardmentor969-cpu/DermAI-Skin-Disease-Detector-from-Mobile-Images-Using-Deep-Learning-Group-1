"""Grad-CAM (Gradient-weighted Class Activation Mapping) implementation for CNN explainability."""

import base64
import io
from typing import Dict, Optional, Tuple, Union
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import matplotlib.cm as cm
except ImportError:
    cm = None


class GradCAM:
    """Computes Grad-CAM activation heatmaps for convolutional neural networks."""

    def __init__(self, model: nn.Module, target_layer: Optional[nn.Module] = None):
        self.model = model
        self.model.eval()

        # Identify target layer if not explicitly provided
        if target_layer is None:
            if hasattr(model, "features"):
                # MobileNetV3 / EfficientNet features backbone
                self.target_layer = model.features[-1]
            else:
                # Fallback to last conv module found
                conv_modules = [m for m in model.modules() if isinstance(m, nn.Conv2d)]
                if conv_modules:
                    self.target_layer = conv_modules[-1]
                else:
                    raise ValueError("Could not find a convolutional target layer in the model.")
        else:
            self.target_layer = target_layer

        self.activations = None
        self.gradients = None
        self._hook_handles = []
        self._register_hooks()

    def _register_hooks(self):
        """Register forward and backward hooks on the target convolutional layer."""
        def forward_hook(module, input, output):
            self.activations = output.detach()

        def backward_hook(module, grad_input, grad_output):
            self.gradients = grad_output[0].detach()

        h_fwd = self.target_layer.register_forward_hook(forward_hook)
        h_bwd = self.target_layer.register_full_backward_hook(backward_hook)
        self._hook_handles.extend([h_fwd, h_bwd])

    def remove_hooks(self):
        """Clean up registered hooks."""
        for handle in self._hook_handles:
            handle.remove()
        self._hook_handles.clear()

    def generate_heatmap(
        self,
        input_tensor: torch.Tensor,
        target_class_idx: Optional[int] = None
    ) -> np.ndarray:
        """Generate 2D normalized Grad-CAM heatmap array [0, 1]."""
        self.model.zero_grad()

        # Forward pass
        input_tensor.requires_grad_(True)
        logits = self.model(input_tensor)

        if target_class_idx is None:
            target_class_idx = int(torch.argmax(logits, dim=1).item())

        score = logits[0, target_class_idx]
        score.backward()

        # Global average pooling of gradients: weights alpha_k
        gradients = self.gradients[0]  # Shape: [C, H, W]
        activations = self.activations[0]  # Shape: [C, H, W]

        weights = torch.mean(gradients, dim=(1, 2), keepdim=True)  # Shape: [C, 1, 1]

        # Weighted combination of activation maps
        cam = torch.sum(weights * activations, dim=0)  # Shape: [H, W]

        # Apply ReLU to retain only features with positive contribution
        cam = F.relu(cam).cpu().numpy()

        # Normalize between 0 and 1
        cam_min, cam_max = np.min(cam), np.max(cam)
        if cam_max - cam_min > 1e-8:
            cam = (cam - cam_min) / (cam_max - cam_min)
        else:
            cam = np.zeros_like(cam)

        return cam

    def generate_visuals(
        self,
        input_tensor: torch.Tensor,
        original_pil_image: Image.Image,
        target_class_idx: Optional[int] = None,
        alpha: float = 0.5
    ) -> Tuple[Image.Image, str, str]:
        """Generate visual overlay and pure heatmap, returning PIL overlay, overlay base64, and pure heatmap base64."""
        cam = self.generate_heatmap(input_tensor, target_class_idx)

        w, h = original_pil_image.size
        # Resize heatmap to match original image dimensions using PIL
        cam_pil = Image.fromarray((cam * 255).astype(np.uint8)).resize((w, h), resample=Image.Resampling.BILINEAR)
        cam_arr = np.array(cam_pil) / 255.0

        # Apply Jet colormap (matplotlib if available, else exact NumPy Jet LUT)
        if cm is not None:
            colormap = cm.get_cmap("jet")
            colored_heatmap = colormap(cam_arr)[:, :, :3]  # RGB, float 0..1
            colored_heatmap = (colored_heatmap * 255).astype(np.uint8)
        else:
            # Exact Jet colormap interpolation across standard keypoints
            xp = np.array([0.0, 0.11, 0.34, 0.65, 0.89, 1.0])
            r_fp = np.array([0.0, 0.0, 0.0, 1.0, 1.0, 0.5])
            g_fp = np.array([0.0, 0.0, 1.0, 1.0, 0.0, 0.0])
            b_fp = np.array([0.5, 1.0, 1.0, 0.0, 0.0, 0.0])
            flat = cam_arr.ravel()
            r = np.interp(flat, xp, r_fp)
            g = np.interp(flat, xp, g_fp)
            b = np.interp(flat, xp, b_fp)
            colored_heatmap = (
                np.stack([r, g, b], axis=-1).reshape(h, w, 3) * 255.0
            ).astype(np.uint8)

        heatmap_pil = Image.fromarray(colored_heatmap)
        overlay = Image.blend(original_pil_image.convert("RGB"), heatmap_pil, alpha=alpha)

        # Encode overlay to Base64 JPEG
        buf_overlay = io.BytesIO()
        overlay.save(buf_overlay, format="JPEG", quality=88)
        overlay_base64 = f"data:image/jpeg;base64,{base64.b64encode(buf_overlay.getvalue()).decode('utf-8')}"

        # Encode pure heatmap to Base64 JPEG
        buf_heatmap = io.BytesIO()
        heatmap_pil.save(buf_heatmap, format="JPEG", quality=88)
        heatmap_base64 = f"data:image/jpeg;base64,{base64.b64encode(buf_heatmap.getvalue()).decode('utf-8')}"

        return overlay, overlay_base64, heatmap_base64

    def generate_overlay(
        self,
        input_tensor: torch.Tensor,
        original_pil_image: Image.Image,
        target_class_idx: Optional[int] = None,
        alpha: float = 0.5
    ) -> Tuple[Image.Image, str]:
        """Generate visual overlay and return PIL image and Base64 encoded JPEG."""
        overlay, overlay_base64, _ = self.generate_visuals(input_tensor, original_pil_image, target_class_idx, alpha)
        return overlay, overlay_base64
