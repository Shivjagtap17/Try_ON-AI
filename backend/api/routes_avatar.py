"""3D Avatar Generation, Multi-View Validation, Storage, and MGN Inspector API routes."""

from __future__ import annotations

from dataclasses import asdict
from typing import List, Optional

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, UploadFile, status
from PIL import Image
from sqlalchemy.orm import Session

from backend.api.schemas import (
    AvatarOut,
    MGNExportOut,
    MGNSubjectOut,
    MultiViewValidationResponse,
)
from backend.authentication.security import get_optional_user
from backend.avatar.service import avatar_to_out, get_avatar_service
from backend.core.config import get_settings
from backend.image_processing.validator import validate_and_save_clothing_image
from database.models import AvatarRecord, User, get_db
from datasets.mgn_inspector import export_mgn_subject_glbs, list_mgn_subjects

router = APIRouter(prefix="/api/avatar", tags=["avatar"])


async def _read_upload_pil(upload: UploadFile) -> Image.Image:
    settings = get_settings()
    saved_path, rgb = await validate_and_save_clothing_image(
        upload, settings.resolve_path(settings.uploads_dir)
    )
    saved_path.unlink(missing_ok=True)
    return rgb


@router.post("/validate", response_model=MultiViewValidationResponse)
async def validate_multiview_photos(
    front: UploadFile = File(...),
    side: UploadFile = File(...),
    back: UploadFile = File(...),
) -> MultiViewValidationResponse:
    f_img = await _read_upload_pil(front)
    s_img = await _read_upload_pil(side)
    b_img = await _read_upload_pil(back)
    service = get_avatar_service()
    _, resp = service.validate_views({"front": f_img, "side": s_img, "back": b_img})
    return resp


@router.post("/generate", response_model=AvatarOut, status_code=status.HTTP_201_CREATED)
async def generate_avatar(
    front: UploadFile = File(...),
    side: UploadFile = File(...),
    back: UploadFile = File(...),
    name: str = Form(default="My 3D Avatar"),
    target_height_cm: Optional[float] = Form(default=None),
    allow_warnings: bool = Form(default=True),
    user: Optional[User] = Depends(get_optional_user),
    db: Session = Depends(get_db),
) -> AvatarOut:
    f_img = await _read_upload_pil(front)
    s_img = await _read_upload_pil(side)
    b_img = await _read_upload_pil(back)
    service = get_avatar_service()
    try:
        avatar_out, _ = service.generate_and_save_avatar(
            db=db,
            user=user,
            avatar_name=name,
            front_img=f_img,
            side_img=s_img,
            back_img=b_img,
            target_height_cm=target_height_cm,
            allow_soft_warnings=allow_warnings,
        )
        return avatar_out
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc)) from exc


@router.get("/list", response_model=List[AvatarOut])
def list_saved_avatars(
    user: Optional[User] = Depends(get_optional_user),
    db: Session = Depends(get_db),
) -> List[AvatarOut]:
    service = get_avatar_service()
    return service.list_avatars(db, user)


@router.get("/mgn/subjects", response_model=List[MGNSubjectOut])
def get_mgn_subjects(limit_per_part: int = Query(default=15, ge=1, le=50)) -> List[MGNSubjectOut]:
    return [MGNSubjectOut(**asdict(s)) for s in list_mgn_subjects(limit_per_part=limit_per_part)]


@router.post("/mgn/export/{part}/{subject_id}", response_model=MGNExportOut)
def export_mgn_subject(part: str, subject_id: str) -> MGNExportOut:
    if part not in ("part1", "part2"):
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Part must be 'part1' or 'part2'.")
    try:
        manifest = export_mgn_subject_glbs(part, subject_id)
        return MGNExportOut(**manifest)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc


@router.get("/{avatar_id}", response_model=AvatarOut)
def get_avatar(
    avatar_id: int,
    db: Session = Depends(get_db),
) -> AvatarOut:
    rec = db.get(AvatarRecord, avatar_id)
    if rec is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Avatar not found.")
    return avatar_to_out(rec)
