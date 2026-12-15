"""
Grad-CAM storage, /tmp fallback, lazy generation, and case-level regeneration service.
"""

import os
import tempfile
import logging
from pathlib import Path
from typing import Optional, Dict, Any

from sqlalchemy.orm import Session

from app.models.case import Case
from app.models.image import Image
from app.models.prediction import Prediction
from app.services.storage_service import storage_service

logger = logging.getLogger("dermai.gradcam_service")


def _get_local_gradcam_dir() -> Path:
    """Returns writable local fallback directory (/tmp/dermai_gradcam on POSIX, system temp on Windows)."""
    if os.name != "nt":
        target = Path("/tmp/dermai_gradcam")
    else:
        target = Path(tempfile.gettempdir()) / "dermai_gradcam"
    target.mkdir(parents=True, exist_ok=True)
    return target


def _save_local_fallback(filename: str, data: bytes) -> Path:
    local_dir = _get_local_gradcam_dir()
    file_path = local_dir / filename
    file_path.write_bytes(data)
    logger.warning(f"[GradCAM Storage] Saved local fallback PNG to {file_path}")
    return file_path


def _load_local_fallback(filename: str) -> Optional[bytes]:
    candidates = [_get_local_gradcam_dir() / filename]
    if os.name == "nt":
        posix_style = Path("/tmp/dermai_gradcam") / filename
        if posix_style != candidates[0]:
            candidates.append(posix_style)
    for path in candidates:
        if path.is_file():
            try:
                return path.read_bytes()
            except Exception as exc:
                logger.debug(f"[GradCAM Storage] Failed reading local fallback {path}: {exc}")
    return None


def save_gradcam_artifacts(
    image_id: Optional[int],
    overlay_bytes: Optional[bytes],
    heatmap_bytes: Optional[bytes] = None,
    case_id: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Uploads Grad-CAM overlay & heatmap PNG bytes to MinIO.
    If MinIO upload fails, persists PNGs locally to /tmp so streaming endpoints always succeed.
    """
    gradcam_key: Optional[str] = None
    minio_ok = True

    if overlay_bytes and image_id is not None:
        overlay_keys = [
            f"gradcam/overlay/{image_id}.png",
            f"gradcam/{image_id}.png",
        ]
        for key in overlay_keys:
            try:
                storage_service.upload_file(
                    file_bytes=overlay_bytes,
                    storage_key=key,
                    content_type="image/png",
                )
                logger.info(f"[GradCAM Storage] MinIO upload succeeded: key={key} ({len(overlay_bytes)} bytes)")
                gradcam_key = f"gradcam/{image_id}.png"
            except Exception as exc:
                minio_ok = False
                logger.error(f"[GradCAM Storage] MinIO upload FAILED for key={key}: {exc}")

        if not minio_ok:
            _save_local_fallback(f"overlay_{image_id}.png", overlay_bytes)
            if case_id is not None:
                _save_local_fallback(f"case_{case_id}_overlay.png", overlay_bytes)
            gradcam_key = gradcam_key or f"gradcam/{image_id}.png"

    if heatmap_bytes and image_id is not None:
        hm_key = f"gradcam/heatmap/{image_id}.png"
        try:
            storage_service.upload_file(
                file_bytes=heatmap_bytes,
                storage_key=hm_key,
                content_type="image/png",
            )
            logger.info(f"[GradCAM Storage] MinIO upload succeeded: key={hm_key} ({len(heatmap_bytes)} bytes)")
        except Exception as exc:
            minio_ok = False
            logger.error(f"[GradCAM Storage] MinIO upload FAILED for key={hm_key}: {exc}")
            _save_local_fallback(f"heatmap_{image_id}.png", heatmap_bytes)
            if case_id is not None:
                _save_local_fallback(f"case_{case_id}_heatmap.png", heatmap_bytes)

    return {
        "gradcam_key": gradcam_key,
        "gradcam_url": f"/api/cases/{case_id}/gradcam" if case_id is not None else None,
        "storage": "minio" if minio_ok else "local_tmp",
    }


def load_gradcam_bytes(
    image_id: Optional[int],
    img_type: str = "overlay",
    case_id: Optional[int] = None,
) -> Optional[bytes]:
    """
    Loads Grad-CAM PNG bytes from MinIO first, then falls back to /tmp local files.
    """
    norm_type = (img_type or "overlay").strip().lower()
    if image_id is not None:
        keys = (
            [f"gradcam/heatmap/{image_id}.png", f"gradcam/{image_id}.png"]
            if norm_type == "heatmap"
            else [f"gradcam/overlay/{image_id}.png", f"gradcam/{image_id}.png"]
        )
        for key in keys:
            try:
                data = storage_service.get_file(key)
                if data:
                    return data
            except Exception:
                continue

        # Local /tmp fallback lookup
        local_names = (
            [f"heatmap_{image_id}.png"]
            if norm_type == "heatmap"
            else [f"overlay_{image_id}.png"]
        )
        if case_id is not None:
            local_names.append(f"case_{case_id}_{'heatmap' if norm_type == 'heatmap' else 'overlay'}.png")

        for name in local_names:
            local_data = _load_local_fallback(name)
            if local_data:
                return local_data

    return None


def ensure_case_gradcam(
    case: Case,
    db: Session,
    force_regenerate: bool = False,
) -> Optional[str]:
    """
    Ensures a case has a generated Grad-CAM overlay saved in MinIO (or /tmp fallback)
    and updates case.gradcam_url in PostgreSQL.
    """
    images = list(case.images or [])
    if not images:
        images = (
            db.query(Image)
            .filter(Image.case_id == case.id)
            .order_by(Image.id.desc())
            .all()
        )
    if not images:
        return None

    primary_image = images[-1]

    if not force_regenerate and case.gradcam_url:
        existing_bytes = load_gradcam_bytes(primary_image.id, "overlay", case_id=case.id)
        if existing_bytes:
            return case.gradcam_url

    # Load original image bytes from MinIO
    try:
        image_bytes = storage_service.get_file(primary_image.storage_key)
    except Exception as exc:
        logger.warning(
            f"[GradCAM Service] Cannot load original image '{primary_image.storage_key}' "
            f"for case #{case.id}: {exc}"
        )
        return case.gradcam_url

    # Determine target class from latest prediction if available
    latest_pred = (
        db.query(Prediction)
        .filter(Prediction.image_id == primary_image.id)
        .order_by(Prediction.created_at.desc(), Prediction.id.desc())
        .first()
    )
    target_class = latest_pred.predicted_class if latest_pred else None

    from app.services.inference import inference_service

    result = inference_service.generate_gradcam_for_image(
        image_input=image_bytes,
        image_id=primary_image.id,
        target_class=target_class,
        case_id=case.id,
    )
    if result and result.get("overlay_bytes"):
        gradcam_url = f"/api/cases/{case.id}/gradcam"
        case.gradcam_url = gradcam_url
        db.commit()
        db.refresh(case)
        return case.gradcam_url

    return case.gradcam_url
