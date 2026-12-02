"""Image preprocessing and augmentation pipeline for DermAI.

Provides deterministic transforms for validation, testing, and inference,
as well as stochastic data augmentations for model training.
Includes EXIF orientation correction and color space harmonization.
"""

from pathlib import Path
from typing import Optional, Tuple, Union
from PIL import Image, ImageOps, ImageEnhance, ImageFilter

try:
    import torch
    from torchvision import transforms
except ImportError:
    torch = None
    transforms = None


# Standard ImageNet normalization parameters expected by pretrained MobileNetV3 / EfficientNet
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
DEFAULT_IMAGE_SIZE = (224, 224)


def fix_exif_orientation(image: Image.Image) -> Image.Image:
    """Correct EXIF orientation tag produced by mobile phone camera captures."""
    try:
        return ImageOps.exif_transpose(image)
    except Exception:
        return image


def ensure_rgb(image: Image.Image) -> Image.Image:
    """Ensure image is converted to 3-channel RGB mode, handling RGBA, grayscale, or CMYK."""
    if image.mode == "RGB":
        return image
    if image.mode in ("RGBA", "LA"):
        # Alpha compositing over neutral background
        background = Image.new("RGB", image.size, (255, 255, 255))
        if image.mode == "RGBA":
            background.paste(image, mask=image.split()[3])
        else:
            background.paste(image.convert("RGB"), mask=image.split()[1])
        return background
    return image.convert("RGB")


def apply_optional_enhancements(
    image: Image.Image,
    enhance_contrast: bool = False,
    contrast_factor: float = 1.05,
    denoise: bool = False
) -> Image.Image:
    """Apply mild contrast adjustment or smoothing if configured."""
    result = image
    if denoise:
        result = result.filter(ImageFilter.SMOOTH_MORE)
    if enhance_contrast and contrast_factor != 1.0:
        enhancer = ImageEnhance.Contrast(result)
        result = enhancer.enhance(contrast_factor)
    return result


def get_training_transforms(image_size: Tuple[int, int] = DEFAULT_IMAGE_SIZE):
    """Return composed training transformations with mild augmentations.
    
    Augmentations:
    - Random horizontal & vertical flips
    - Small rotations (+/- 15 degrees)
    - Mild color jitter (brightness, contrast, saturation)
    - Resize and center crop
    - Tensor conversion and ImageNet normalization
    """
    if transforms is None:
        raise ImportError("torchvision is required for get_training_transforms()")

    return transforms.Compose([
        transforms.Lambda(fix_exif_orientation),
        transforms.Lambda(ensure_rgb),
        transforms.Resize((int(image_size[0] * 1.1), int(image_size[1] * 1.1))),
        transforms.RandomResizedCrop(image_size, scale=(0.85, 1.0)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.5),
        transforms.RandomRotation(degrees=15),
        transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1, hue=0.02),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
    ])


def get_inference_transforms(image_size: Tuple[int, int] = DEFAULT_IMAGE_SIZE):
    """Return deterministic transformations for validation, testing, and production inference.
    
    Guarantees consistent, reproducible preprocessing across all evaluation pipelines:
    - EXIF transpose
    - RGB conversion
    - Resize to slightly larger dimension + CenterCrop
    - Tensor conversion and ImageNet normalization
    """
    if transforms is None:
        raise ImportError("torchvision is required for get_inference_transforms()")

    return transforms.Compose([
        transforms.Lambda(fix_exif_orientation),
        transforms.Lambda(ensure_rgb),
        transforms.Resize(image_size, interpolation=transforms.InterpolationMode.BILINEAR),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
    ])


def preprocess_image_for_model(
    image_input: Union[str, Path, Image.Image, bytes],
    image_size: Tuple[int, int] = DEFAULT_IMAGE_SIZE,
    device: Optional[Union[str, "torch.device"]] = None
) -> Tuple["torch.Tensor", Image.Image]:
    """Complete end-to-end inference preprocessing function.
    
    Returns:
    - tensor: Normalized 4D torch.Tensor [1, 3, H, W] ready for model input.
    - pil_image: Standardized RGB PIL Image for display and Grad-CAM overlay.
    """
    import io
    if isinstance(image_input, (str, Path)):
        pil_img = Image.open(image_input)
    elif isinstance(image_input, bytes):
        pil_img = Image.open(io.BytesIO(image_input))
    elif isinstance(image_input, Image.Image):
        pil_img = image_input.copy()
    else:
        raise ValueError(f"Unsupported image input type: {type(image_input)}")

    pil_img = fix_exif_orientation(pil_img)
    pil_img = ensure_rgb(pil_img)

    transform = get_inference_transforms(image_size)
    tensor = transform(pil_img).unsqueeze(0)  # Shape: [1, 3, H, W]

    if device and torch:
        tensor = tensor.to(device)

    return tensor, pil_img
