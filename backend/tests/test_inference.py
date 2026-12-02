"""Unit and integration tests for Model Inference and Grad-CAM explainability."""

from pathlib import Path
from PIL import Image, ImageDraw
import pytest
import torch

from ml.explainability.gradcam import GradCAM
from ml.inference.predictor import SkinLesionPredictor
from ml.training.trainer import build_model


@pytest.fixture
def mock_checkpoint_path(tmp_path: Path) -> Path:
    """Create a valid temporary PyTorch checkpoint with initialized MobileNetV3 weights."""
    model = build_model(architecture="mobilenet_v3_small", num_classes=7, pretrained=False)
    classes = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
    class_to_idx = {c: i for i, c in enumerate(classes)}
    idx_to_class = {str(i): c for i, c in enumerate(classes)}

    payload = {
        "epoch": 1,
        "architecture": "mobilenet_v3_small",
        "model_state_dict": model.state_dict(),
        "class_mapping": {
            "classes": classes,
            "class_to_idx": class_to_idx,
            "idx_to_class": idx_to_class,
            "num_classes": 7
        },
        "num_classes": 7,
        "model_version": "mobilenet_v3_small-test"
    }

    ckpt_path = tmp_path / "test_checkpoint.pth"
    torch.save(payload, ckpt_path)
    return ckpt_path


@pytest.fixture
def sample_test_image() -> Image.Image:
    """Generate a test image with distinct shapes for Grad-CAM activation."""
    img = Image.new("RGB", (224, 224), color=(200, 180, 170))
    draw = ImageDraw.Draw(img)
    draw.ellipse([80, 80, 150, 150], fill=(80, 40, 20), outline=(0, 0, 0))
    return img


class TestGradCAM:
    """Test suite for GradCAM explainability module."""

    def test_gradcam_overlay_generation(self, sample_test_image: Image.Image):
        model = build_model(architecture="mobilenet_v3_small", num_classes=7, pretrained=False)
        model.eval()

        gradcam = GradCAM(model)
        # Create input tensor [1, 3, 224, 224]
        from ml.preprocessing.transforms import get_inference_transforms
        transform = get_inference_transforms((224, 224))
        tensor = transform(sample_test_image).unsqueeze(0)

        overlay_img, b64_str = gradcam.generate_overlay(tensor, sample_test_image, target_class_idx=0)

        assert overlay_img.size == sample_test_image.size
        assert b64_str.startswith("data:image/jpeg;base64,")
        assert len(b64_str) > 100

        gradcam.remove_hooks()


class TestPredictor:
    """Test suite for SkinLesionPredictor service."""

    def test_missing_checkpoint_handling(self):
        predictor = SkinLesionPredictor(checkpoint_path="models/checkpoints/non_existent.pth")
        assert predictor.is_ready() is False
        with pytest.raises(RuntimeError):
            predictor.predict(Image.new("RGB", (224, 224)))

    def test_predictor_with_valid_checkpoint(
        self,
        mock_checkpoint_path: Path,
        sample_test_image: Image.Image
    ):
        predictor = SkinLesionPredictor(checkpoint_path=mock_checkpoint_path, device="cpu")
        assert predictor.is_ready() is True

        result = predictor.predict(sample_test_image, generate_gradcam=True)

        assert "predicted_class" in result
        assert result["predicted_class"] in predictor.classes
        assert 0.0 <= result["confidence_score"] <= 1.0
        assert len(result["top_predictions"]) == 3
        assert len(result["class_probabilities"]) == 7
        assert result["explainability"] is not None
        assert result["explainability"]["overlay_base64"].startswith("data:image/jpeg;base64,")
        assert result["inference_time_ms"] > 0
