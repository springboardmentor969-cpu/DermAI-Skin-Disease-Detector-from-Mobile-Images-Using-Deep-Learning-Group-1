"""Image upload validation and security utilities."""

import io
from pathlib import Path
from typing import Set, Tuple
from fastapi import HTTPException, UploadFile, status
from PIL import Image

ALLOWED_EXTENSIONS: Set[str] = {".jpg", ".jpeg", ".png", ".webp"}
ALLOWED_MIME_TYPES: Set[str] = {
    "image/jpeg",
    "image/png",
    "image/webp",
    "image/x-png"
}
MAX_FILE_SIZE_BYTES = 10 * 1024 * 1024  # 10 MB
MIN_DIMENSION = 150
MAX_DIMENSION = 6000


async def validate_image_upload(file: UploadFile) -> Tuple[bytes, Image.Image]:
    """Validate uploaded image file format, size, dimensions, and readability.
    
    Returns:
    - raw_bytes: Raw bytes of the uploaded file.
    - pil_image: Verified PIL Image object in RGB mode.
    
    Raises:
    - HTTPException: With clear, safe error message if validation fails.
    """
    # 1. Check filename extension
    if not file.filename:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file must have a filename."
        )

    file_ext = Path(file.filename).suffix.lower()
    if file_ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported file format '{file_ext}'. Allowed formats: {', '.join(sorted(ALLOWED_EXTENSIONS))}."
        )

    # 2. Check content-type header if present
    if file.content_type and file.content_type.lower() not in ALLOWED_MIME_TYPES:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid MIME type '{file.content_type}'. Must be a valid JPEG, PNG, or WebP image."
        )

    # 3. Read content and verify size
    try:
        content = await file.read()
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Failed to read uploaded image stream."
        )

    if len(content) == 0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file is empty (0 bytes)."
        )

    if len(content) > MAX_FILE_SIZE_BYTES:
        max_mb = MAX_FILE_SIZE_BYTES // (1024 * 1024)
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"File exceeds maximum allowed size of {max_mb} MB."
        )

    # 4. Verify image readability and dimensions using PIL
    try:
        with Image.open(io.BytesIO(content)) as img:
            img.verify()
        
        # Re-open after verify
        pil_image = Image.open(io.BytesIO(content)).convert("RGB")
        w, h = pil_image.size

        if w < MIN_DIMENSION or h < MIN_DIMENSION:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=f"Image resolution too small ({w}x{h}). Minimum required dimension is {MIN_DIMENSION}x{MIN_DIMENSION} pixels."
            )

        if w > MAX_DIMENSION or h > MAX_DIMENSION:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=f"Image resolution too large ({w}x{h}). Maximum supported dimension is {MAX_DIMENSION}x{MAX_DIMENSION} pixels."
            )

        return content, pil_image

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Corrupted or unreadable image file: {str(e)}"
        )
