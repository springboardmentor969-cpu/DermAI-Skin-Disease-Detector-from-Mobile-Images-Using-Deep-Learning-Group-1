"""Automated unit tests for image quality heuristics and validation."""

import io
import numpy as np
from PIL import Image, ImageDraw, ImageFilter
import pytest

from ml.quality.image_quality import ImageQualityAssessor, assess_image_quality
from ml.preprocessing.transforms import (
    fix_exif_orientation,
    ensure_rgb,
    apply_optional_enhancements,
)


@pytest.fixture
def sharp_image() -> Image.Image:
    """Create a high-contrast, sharp synthetic image with balanced illumination."""
    img = Image.new("RGB", (300, 300), color=(190, 170, 160))
    draw = ImageDraw.Draw(img)
    # Draw sharp borders and geometric textures to create high frequency gradients
    for i in range(10, 280, 20):
        draw.rectangle([i, i, i + 15, i + 15], fill=(30, 80, 150), outline=(0, 0, 0))
    return img



@pytest.fixture
def blurred_image(sharp_image: Image.Image) -> Image.Image:
    """Create a heavily blurred version of the image."""
    return sharp_image.filter(ImageFilter.GaussianBlur(radius=12))


@pytest.fixture
def dark_image() -> Image.Image:
    """Create a heavily underexposed image."""
    return Image.new("RGB", (300, 300), color=(10, 10, 10))


@pytest.fixture
def washed_out_image() -> Image.Image:
    """Create a heavily overexposed image."""
    return Image.new("RGB", (300, 300), color=(250, 250, 250))


@pytest.fixture
def tiny_image() -> Image.Image:
    """Create an image below minimum resolution threshold."""
    return Image.new("RGB", (80, 80), color=(128, 128, 128))


class TestImageQualityAssessment:
    """Test suite for ImageQualityAssessor."""

    def test_sharp_image_passes_quality(self, sharp_image: Image.Image):
        assessor = ImageQualityAssessor()
        result = assessor.evaluate(sharp_image)

        assert result.quality_status in ["Good", "Review"]
        assert result.accepted_for_analysis is True
        assert result.blur_score > assessor.blur_poor_threshold
        assert result.resolution == (300, 300)

    def test_blurred_image_detected(self, blurred_image: Image.Image):
        assessor = ImageQualityAssessor()
        result = assessor.evaluate(blurred_image)

        assert result.blur_score < assessor.blur_review_threshold
        assert any("blur" in msg.lower() for msg in result.quality_messages)

    def test_low_resolution_rejection(self, tiny_image: Image.Image):
        assessor = ImageQualityAssessor(min_width=150, min_height=150)
        result = assessor.evaluate(tiny_image)

        assert result.quality_status == "Poor"
        assert result.accepted_for_analysis is False
        assert any("resolution" in msg.lower() for msg in result.quality_messages)

    def test_underexposed_image_detected(self, dark_image: Image.Image):
        assessor = ImageQualityAssessor()
        result = assessor.evaluate(dark_image)

        assert result.brightness_score < assessor.brightness_min_acceptable
        assert any("dark" in msg.lower() or "underexposed" in msg.lower() for msg in result.quality_messages)

    def test_overexposed_image_detected(self, washed_out_image: Image.Image):
        assessor = ImageQualityAssessor()
        result = assessor.evaluate(washed_out_image)

        assert result.brightness_score > assessor.brightness_max_acceptable
        assert any("overexposed" in msg.lower() or "washed out" in msg.lower() for msg in result.quality_messages)

    def test_corrupted_bytes_handling(self):
        assessor = ImageQualityAssessor()
        invalid_bytes = b"NOT_A_VALID_JPEG_HEADER_12345"
        result = assessor.evaluate(invalid_bytes)

        assert result.quality_status == "Poor"
        assert result.accepted_for_analysis is False
        assert any("corrupted" in msg.lower() or "invalid" in msg.lower() for msg in result.quality_messages)


class TestPreprocessingTransforms:
    """Test suite for preprocessing utilities."""

    def test_ensure_rgb_from_rgba(self):
        rgba = Image.new("RGBA", (200, 200), color=(100, 150, 200, 128))
        rgb = ensure_rgb(rgba)
        assert rgb.mode == "RGB"
        assert rgb.size == (200, 200)

    def test_ensure_rgb_from_grayscale(self):
        gray = Image.new("L", (200, 200), color=128)
        rgb = ensure_rgb(gray)
        assert rgb.mode == "RGB"

    def test_optional_enhancements(self, sharp_image: Image.Image):
        enhanced = apply_optional_enhancements(sharp_image, enhance_contrast=True, contrast_factor=1.1, denoise=True)
        assert enhanced.size == sharp_image.size
        assert enhanced.mode == "RGB"
