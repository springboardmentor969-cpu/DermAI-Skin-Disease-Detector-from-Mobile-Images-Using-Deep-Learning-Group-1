"""Reusable model inference engine for skin lesion classification."""

import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union
import numpy as np
from PIL import Image
import torch

import torch.nn.functional as F

from ml.data.split import get_class_mapping
from ml.explainability.gradcam import GradCAM
from ml.explainability.lesion_segmentation import analyze_lesion_visuals, evaluate_clinical_review
from ml.preprocessing.transforms import (
    DEFAULT_IMAGE_SIZE,
    get_inference_transforms,
    preprocess_image_for_model
)
from ml.training.trainer import build_model

# Clinical descriptive names
HAM10000_CLASS_NAMES = {
    "akiec": "Actinic keratoses and intraepithelial carcinoma / Bowen's disease",
    "bcc": "Basal cell carcinoma",
    "bkl": "Benign keratosis-like lesions (solar lentigines / seborrheic keratoses)",
    "df": "Dermatofibroma",
    "mel": "Melanoma",
    "nv": "Melanocytic nevi (Common moles)",
    "vasc": "Vascular lesions (angiomas, pyogenic granulomas)"
}


class SkinLesionPredictor:
    """Production inference service for skin lesion classification."""

    def __init__(
        self,
        checkpoint_path: Union[str, Path] = "models/checkpoints/mobilenet_v3_best.pth",
        device: Optional[str] = None
    ):
        self.checkpoint_path = Path(checkpoint_path)
        self.device = torch.device(device if device else ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model = None
        self.architecture = None
        self.model_version = None
        self.class_mapping = None
        self.classes = []
        self.class_to_idx = {}
        self.idx_to_class = {}
        self.gradcam = None

        if self.checkpoint_path.exists():
            self._load_checkpoint()
        else:
            print(f"[!] Predictor notice: Checkpoint not found at '{self.checkpoint_path}'.")

    def _load_checkpoint(self):
        """Load checkpoint weights, class mapping, and construct model architecture."""
        try:
            checkpoint = torch.load(self.checkpoint_path, map_location=self.device, weights_only=False)
            self.architecture = checkpoint.get("architecture", "mobilenet_v3_large")
            self.model_version = checkpoint.get("model_version", f"{self.architecture}-v1")
            self.class_mapping = checkpoint.get("class_mapping", get_class_mapping())

            self.classes = self.class_mapping["classes"]
            self.class_to_idx = self.class_mapping["class_to_idx"]
            self.idx_to_class = {int(k): v for k, v in self.class_mapping.get("idx_to_class", {}).items()}

            num_classes = len(self.classes)
            self.model = build_model(architecture=self.architecture, num_classes=num_classes, pretrained=False)
            self.model.load_state_dict(checkpoint["model_state_dict"])
            self.model.to(self.device)
            self.model.eval()

            # Initialize GradCAM instance
            self.gradcam = GradCAM(self.model)

            print(f"[+] SkinLesionPredictor successfully initialized on device '{self.device}'.")
            print(f"    Backbone: {self.architecture} | Version: {self.model_version} | Classes: {num_classes}")

        except Exception as e:
            print(f"[!] Error loading checkpoint: {e}")
            self.model = None

    def is_ready(self) -> bool:
        """Return True if model weights are loaded and predictor is operational."""
        return self.model is not None

    def predict(
        self,
        image_input: Union[str, Path, Image.Image, bytes],
        generate_gradcam: bool = True,
        temperature: float = 1.0,
        use_tta: bool = True,
        quality_status: str = "Good"
    ) -> Dict:
        """Perform end-to-end inference on a single image with optional TTA and lesion analysis.
        
        Returns:
        - predicted_class: Diagnostic code string
        - confidence_score: Softmax probability for predicted class (0.0 to 1.0)
        - top_predictions: Top-3 classes with percentages
        - class_probabilities: Full probability distribution
        - inference_time_ms: Computation duration in milliseconds
        - explainability: Grad-CAM + lesion segmentation visuals
        - clinical_review: Screening rule evaluation summary
        """
        if not self.is_ready():
            raise RuntimeError(
                f"Predictor is not ready. Checkpoint missing at '{self.checkpoint_path}'. Train a model first."
            )

        start_time = time.perf_counter()

        # 1. Preprocess image
        input_tensor, pil_rgb = preprocess_image_for_model(
            image_input=image_input,
            image_size=DEFAULT_IMAGE_SIZE,
            device=self.device
        )

        # 2. Lesion segmentation, contour overlay, binary mask & preprocessed preview
        lesion_visuals = None
        try:
            lesion_visuals = analyze_lesion_visuals(pil_rgb, target_size=DEFAULT_IMAGE_SIZE)
        except Exception as e:
            print(f"[!] Warning: Lesion segmentation note: {e}")
            lesion_visuals = None

        # 3. Forward pass with Test-Time Augmentation (TTA) & temperature scaling
        safe_temp = max(float(temperature), 0.01)
        with torch.inference_mode():
            if use_tta:
                tta_tensors = [
                    input_tensor,
                    torch.flip(input_tensor, dims=[3]),  # Horizontal flip
                    torch.flip(input_tensor, dims=[2]),  # Vertical flip
                ]
                if lesion_visuals and lesion_visuals.get("lesion_crop") is not None:
                    roi_tensor = get_inference_transforms(DEFAULT_IMAGE_SIZE)(
                        lesion_visuals["lesion_crop"]
                    ).unsqueeze(0).to(self.device)
                    tta_tensors.append(roi_tensor)

                batch_tensor = torch.cat(tta_tensors, dim=0)
                logits_batch = self.model(batch_tensor)
                logits = torch.mean(logits_batch, dim=0, keepdim=True)
            else:
                logits = self.model(input_tensor)

            probabilities = F.softmax(logits / safe_temp, dim=1)[0].cpu().numpy()

        pred_idx = int(np.argmax(probabilities))
        pred_class = self.idx_to_class.get(pred_idx, self.classes[pred_idx])
        pred_confidence = float(probabilities[pred_idx])

        # 4. Top-3 predictions
        sorted_indices = np.argsort(probabilities)[::-1][:3]
        top_predictions = []
        for idx in sorted_indices:
            cls_code = self.idx_to_class.get(int(idx), self.classes[idx])
            prob = float(probabilities[idx])
            top_predictions.append({
                "class_code": cls_code,
                "class_name": HAM10000_CLASS_NAMES.get(cls_code, cls_code),
                "probability": round(prob, 4),
                "percentage": round(prob * 100, 2)
            })

        # 5. Full class probabilities dictionary
        class_probs = {
            self.idx_to_class.get(i, self.classes[i]): round(float(probabilities[i]), 4)
            for i in range(len(self.classes))
        }

        # 6. Grad-CAM visual heatmap generation + lesion analysis visuals
        gradcam_payload = None
        if generate_gradcam and self.gradcam is not None:
            try:
                # Grad-CAM requires gradient computation, so we use a clone tensor with autograd enabled
                cam_tensor = input_tensor.clone().detach().to(self.device)
                _, base64_overlay, base64_heatmap = self.gradcam.generate_visuals(
                    input_tensor=cam_tensor,
                    original_pil_image=pil_rgb,
                    target_class_idx=pred_idx,
                    alpha=0.45
                )
                gradcam_payload = {
                    "overlay_base64": base64_overlay,
                    "heatmap_base64": base64_heatmap,
                    "preprocessed_base64": lesion_visuals["preprocessed_base64"] if lesion_visuals else None,
                    "lesion_mask_base64": lesion_visuals["lesion_mask_base64"] if lesion_visuals else None,
                    "lesion_overlay_base64": lesion_visuals["lesion_overlay_base64"] if lesion_visuals else None,
                    "target_layer": "Backbone Feature Convolutions",
                    "explanation_note": "Grad-CAM indicates regions influencing the prediction. It does not prove clinical accuracy."
                }
            except Exception as e:
                print(f"[!] Warning: Grad-CAM generation failure: {e}")
                gradcam_payload = None

        # 7. Clinical review screening rule
        clinical_review = evaluate_clinical_review(
            predicted_class=pred_class,
            confidence_score=pred_confidence,
            class_probabilities=class_probs,
            quality_status=quality_status,
            morphology=lesion_visuals["morphology"] if lesion_visuals else None,
        )
        if lesion_visuals:
            clinical_review["morphology"] = lesion_visuals["morphology"]

        inference_time_ms = (time.perf_counter() - start_time) * 1000

        return {
            "predicted_class": pred_class,
            "confidence_score": round(pred_confidence, 4),
            "top_predictions": top_predictions,
            "class_probabilities": class_probs,
            "inference_time_ms": round(inference_time_ms, 2),
            "model_version": self.model_version,
            "explainability": gradcam_payload,
            "clinical_review": clinical_review,
        }
