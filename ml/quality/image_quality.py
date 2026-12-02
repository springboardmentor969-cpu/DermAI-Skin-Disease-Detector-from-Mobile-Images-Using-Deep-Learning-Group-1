"""Image quality assessment module for skin lesion analysis.

Evaluates uploaded images using engineering heuristics:
- Blur detection via Laplacian variance
- Brightness and contrast assessment (underexposure / overexposure)
- Minimum resolution and aspect ratio constraints
- File integrity checks

Note: These checks are engineering heuristics to prevent invalid model inputs,
not clinically validated diagnostic quality assessments.
"""

from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union
import numpy as np
from PIL import Image

try:
    import cv2
except ImportError:
    cv2 = None


@dataclass
class ImageQualityResult:
    """Structured result of an image quality assessment."""
    quality_status: str             # "Good", "Review", or "Poor"
    blur_score: float              # Higher means sharper (Laplacian variance)
    brightness_score: float        # Mean pixel intensity (0 to 255)
    resolution: Tuple[int, int]    # (width, height)
    quality_messages: List[str]    # Informational or warning messages
    accepted_for_analysis: bool    # True if suitable for ML inference
    sharpness_score: float = 0.0
    contrast_score: float = 0.0
    color_diversity_score: float = 0.0

    def to_dict(self) -> Dict:
        data = asdict(self)
        data["resolution"] = list(self.resolution)
        data["blur_score"] = round(self.blur_score, 2)
        data["brightness_score"] = round(self.brightness_score, 2)
        data["sharpness_score"] = round(self.sharpness_score, 4)
        data["contrast_score"] = round(self.contrast_score, 4)
        data["color_diversity_score"] = round(self.color_diversity_score, 4)
        return data


class ImageQualityAssessor:
    """Configurable image quality evaluator."""

    def __init__(
        self,
        min_width: int = 150,
        min_height: int = 150,
        blur_poor_threshold: float = 40.0,
        blur_review_threshold: float = 80.0,
        brightness_min_acceptable: float = 35.0,
        brightness_max_acceptable: float = 230.0,
        overexposure_pixel_pct: float = 0.25,
        underexposure_pixel_pct: float = 0.35,
        max_aspect_ratio: float = 3.5
    ):
        self.min_width = min_width
        self.min_height = min_height
        self.blur_poor_threshold = blur_poor_threshold
        self.blur_review_threshold = blur_review_threshold
        self.brightness_min_acceptable = brightness_min_acceptable
        self.brightness_max_acceptable = brightness_max_acceptable
        self.overexposure_pixel_pct = overexposure_pixel_pct
        self.underexposure_pixel_pct = underexposure_pixel_pct
        self.max_aspect_ratio = max_aspect_ratio

    def compute_blur_score(self, pil_gray: Image.Image) -> float:
        """Compute sharpness score using Laplacian variance."""
        arr = np.array(pil_gray, dtype=np.float64)
        if cv2 is not None:
            gray_u8 = np.array(pil_gray, dtype=np.uint8)
            laplacian = cv2.Laplacian(gray_u8, cv2.CV_64F)
            return float(laplacian.var())
        else:
            # Robust NumPy discrete Laplacian approximation fallback
            # L = d2I/dx2 + d2I/dy2
            laplacian = (
                -4 * arr[1:-1, 1:-1]
                + arr[:-2, 1:-1]
                + arr[2:, 1:-1]
                + arr[1:-1, :-2]
                + arr[1:-1, 2:]
            )
            return float(np.var(laplacian))

    def evaluate(self, image_input: Union[str, Path, Image.Image, bytes]) -> ImageQualityResult:
        """Evaluate an image against all quality heuristics."""
        import io
        messages: List[str] = []
        is_poor = False
        is_review = False

        # 1. Load and verify image integrity
        try:
            if isinstance(image_input, (str, Path)):
                img = Image.open(image_input)
            elif isinstance(image_input, bytes):
                img = Image.open(io.BytesIO(image_input))
            elif isinstance(image_input, Image.Image):
                img = image_input
            else:
                return ImageQualityResult(
                    quality_status="Poor",
                    blur_score=0.0,
                    brightness_score=0.0,
                    resolution=(0, 0),
                    quality_messages=["Unsupported input type for image assessment."],
                    accepted_for_analysis=False
                )
            img.verify()
            # Reopen after verify() because verify() clears the image buffer
            if isinstance(image_input, (str, Path)):
                img = Image.open(image_input)
            elif isinstance(image_input, bytes):
                img = Image.open(io.BytesIO(image_input))
            else:
                img = img.copy()
        except Exception as e:
            return ImageQualityResult(
                quality_status="Poor",
                blur_score=0.0,
                brightness_score=0.0,
                resolution=(0, 0),
                quality_messages=[f"Corrupted or invalid image file: {str(e)}"],
                accepted_for_analysis=False
            )

        # 2. Resolution and aspect ratio check
        w, h = img.size
        resolution = (w, h)

        if w < self.min_width or h < self.min_height:
            messages.append(
                f"Low image resolution ({w}x{h}). Minimum recommended resolution is {self.min_width}x{self.min_height}."
            )
            is_poor = True

        aspect_ratio = max(w / max(h, 1), h / max(w, 1))
        if aspect_ratio > self.max_aspect_ratio:
            messages.append(
                f"Unusual aspect ratio ({aspect_ratio:.1f}:1). Image appears excessively stretched or cropped."
            )
            is_review = True

        # 3. Grayscale and Luminance analysis
        rgb_arr = np.array(img.convert("RGB"), dtype=np.float32) / 255.0
        gray = img.convert("L")
        gray_arr = np.array(gray, dtype=np.float32)

        # Normalized quality sub-metrics (0.0 to 1.0)
        contrast_score = float(min(1.0, np.std(gray_arr) / 64.0))
        color_diversity_score = float(min(1.0, np.mean(np.std(rgb_arr, axis=(0, 1))) / 0.22))

        # 4. Blur / Sharpness check
        blur_score = self.compute_blur_score(gray)
        sharpness_score = float(min(1.0, blur_score / 250.0))
        if blur_score < self.blur_poor_threshold:
            messages.append(
                f"Significant motion or focal blur detected (score: {blur_score:.1f}). Features may not be discernible."
            )
            is_poor = True
        elif blur_score < self.blur_review_threshold:
            messages.append(
                f"Slight blur detected (score: {blur_score:.1f}). Lesion analysis can proceed with caution."
            )
            is_review = True

        # 5. Brightness & Exposure check
        mean_brightness = float(np.mean(gray_arr))

        if mean_brightness < self.brightness_min_acceptable:
            messages.append(
                f"Image is heavily underexposed / dark (brightness: {mean_brightness:.1f}/255)."
            )
            is_poor = True
        elif mean_brightness > self.brightness_max_acceptable:
            messages.append(
                f"Image is heavily overexposed / washed out (brightness: {mean_brightness:.1f}/255)."
            )
            is_poor = True

        # Highlight clipping / glare check
        overexposed_pct = float(np.mean(gray_arr > 248))
        if overexposed_pct > self.overexposure_pixel_pct:
            messages.append(
                f"Specular reflection / glare detected ({overexposed_pct*100:.1f}% clipped pixels)."
            )
            is_review = True

        # Shadow clipping check
        underexposed_pct = float(np.mean(gray_arr < 15))
        if underexposed_pct > self.underexposure_pixel_pct:
            messages.append(
                f"Deep shadow detected ({underexposed_pct*100:.1f}% black pixels)."
            )
            is_review = True

        # Determine overall quality status
        if is_poor:
            status = "Poor"
            accepted = False
            if not messages:
                messages.append("Image failed quality threshold criteria.")
        elif is_review:
            status = "Review"
            accepted = True
            if not messages:
                messages.append("Image has minor quality warnings; review recommended.")
        else:
            status = "Good"
            accepted = True
            messages.append("Image resolution, focus, and illumination meet quality criteria.")

        return ImageQualityResult(
            quality_status=status,
            blur_score=blur_score,
            brightness_score=mean_brightness,
            resolution=resolution,
            quality_messages=messages,
            accepted_for_analysis=accepted,
            sharpness_score=sharpness_score,
            contrast_score=contrast_score,
            color_diversity_score=color_diversity_score,
        )


def assess_image_quality(
    image_input: Union[str, Path, Image.Image, bytes],
    assessor: Optional[ImageQualityAssessor] = None
) -> ImageQualityResult:
    """Convenience functional wrapper for image quality evaluation."""
    if assessor is None:
        assessor = ImageQualityAssessor()
    return assessor.evaluate(image_input)
