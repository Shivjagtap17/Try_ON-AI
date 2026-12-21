"""Image validation and safe upload persistence for clothing photographs."""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import Tuple

from fastapi import HTTPException, UploadFile, status
from PIL import Image, UnidentifiedImageError

ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
ALLOWED_PIL_FORMATS = {"JPEG", "PNG", "WEBP"}
MAX_IMAGE_BYTES = 15 * 1024 * 1024  # 15 MB


async def validate_and_save_clothing_image(
    upload: UploadFile,
    upload_dir: Path,
) -> Tuple[Path, Image.Image]:
    """Validate uploaded clothing image (JPG/JPEG/PNG/WEBP) and save to disk."""
    filename = upload.filename or "upload.jpg"
    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported image format '{ext}'. Supported formats: JPG, JPEG, PNG, WEBP.",
        )

    raw = await upload.read()
    if not raw:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Uploaded file is empty.")
    if len(raw) > MAX_IMAGE_BYTES:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"Image exceeds {MAX_IMAGE_BYTES // (1024 * 1024)} MB limit.",
        )

    upload_dir.mkdir(parents=True, exist_ok=True)
    unique_name = f"{uuid.uuid4().hex}{ext}"
    dest = upload_dir / unique_name
    dest.write_bytes(raw)

    try:
        with Image.open(dest) as im:
            im.verify()
        with Image.open(dest) as im2:
            if im2.format not in ALLOWED_PIL_FORMATS:
                dest.unlink(missing_ok=True)
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=f"Invalid image content format '{im2.format}'.",
                )
            rgb = im2.convert("RGB")
            if rgb.width < 32 or rgb.height < 32:
                dest.unlink(missing_ok=True)
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail="Image dimensions must be at least 32x32 pixels.",
                )
            return dest, rgb
    except HTTPException:
        raise
    except (UnidentifiedImageError, OSError) as exc:
        dest.unlink(missing_ok=True)
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Corrupted or unreadable image file: {exc}",
        ) from exc
