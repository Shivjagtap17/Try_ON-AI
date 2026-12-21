"""Avatar generation, validation, storage, and MGN 3D dataset inspection service."""

from __future__ import annotations

import json
import threading
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

from PIL import Image
from sqlalchemy import select
from sqlalchemy.orm import Session

from ai_engine.avatar_reconstruction.reconstructor import MultiViewBodyReconstructor
from ai_engine.human_segmentation.segmenter import HumanSegmenter
from ai_engine.human_segmentation.validator import ViewName, ViewValidationReport, validate_body_view
from ai_engine.mesh_processing.processor import process_and_export_avatar_mesh
from ai_engine.pose_estimation.pose import HumanPoseEstimator
from backend.api.schemas import AvatarOut, MultiViewValidationResponse, ViewValidationOut
from backend.core.config import PROJECT_ROOT, Settings, get_settings
from database.models import AvatarRecord, User


def build_avatar_media_url(path_str: str) -> str:
    norm = path_str.replace("\\", "/")
    if norm.startswith("assets/avatars/"):
        return "/media/avatars/" + norm[len("assets/avatars/") :]
    return "/media/raw/" + norm


def avatar_to_out(rec: AvatarRecord) -> AvatarOut:
    return AvatarOut(
        id=rec.id,
        name=rec.name,
        model_backend=rec.model_backend,
        glb_url=build_avatar_media_url(rec.glb_path),
        obj_url=build_avatar_media_url(rec.obj_path),
        measurements=json.loads(rec.measurements_json or "{}"),
        reconstruction_confidence=rec.reconstruction_confidence,
        metadata=json.loads(rec.metadata_json or "{}"),
        created_at=rec.created_at,
    )


class AvatarService:
    """Singleton service holding CV estimators and Anny 3D reconstructor."""

    def __init__(self, settings: Optional[Settings] = None) -> None:
        self.settings = settings or get_settings()
        self._lock = threading.Lock()
        self._pose: Optional[HumanPoseEstimator] = None
        self._segmenter: Optional[HumanSegmenter] = None
        self._reconstructor: Optional[MultiViewBodyReconstructor] = None

    @property
    def pose(self) -> HumanPoseEstimator:
        if self._pose is None:
            with self._lock:
                if self._pose is None:
                    self._pose = HumanPoseEstimator()
        return self._pose

    @property
    def segmenter(self) -> HumanSegmenter:
        if self._segmenter is None:
            with self._lock:
                if self._segmenter is None:
                    self._segmenter = HumanSegmenter()
        return self._segmenter

    @property
    def reconstructor(self) -> MultiViewBodyReconstructor:
        if self._reconstructor is None:
            with self._lock:
                if self._reconstructor is None:
                    self._reconstructor = MultiViewBodyReconstructor()
        return self._reconstructor

    def validate_views(self, images: Dict[ViewName, Image.Image]) -> tuple[Dict[ViewName, ViewValidationReport], MultiViewValidationResponse]:
        reports: Dict[ViewName, ViewValidationReport] = {}
        out_views: Dict[str, ViewValidationOut] = {}
        for view_name, img in images.items():
            rep = validate_body_view(img, view_name, self.pose, self.segmenter)
            reports[view_name] = rep
            out_views[view_name] = ViewValidationOut(
                view=rep.view,
                passed=rep.passed,
                score=rep.score,
                resolution=[rep.resolution[0], rep.resolution[1]],
                brightness=rep.brightness,
                sharpness=rep.sharpness,
                foreground_ratio=rep.foreground_ratio,
                full_body_visible=rep.full_body_visible,
                issues=rep.issues,
                guidance=rep.guidance,
            )
        resp = MultiViewValidationResponse(
            all_passed=all(r.passed for r in reports.values()),
            views=out_views,
        )
        return reports, resp

    def generate_and_save_avatar(
        self,
        db: Session,
        user: Optional[User],
        avatar_name: str,
        front_img: Image.Image,
        side_img: Image.Image,
        back_img: Image.Image,
        target_height_cm: Optional[float] = None,
        allow_soft_warnings: bool = False,
    ) -> tuple[AvatarOut, MultiViewValidationResponse]:
        reports, val_resp = self.validate_views({"front": front_img, "side": side_img, "back": back_img})

        # Require human detection on at least front view; reject unusable photos unless soft warnings allowed
        if not reports["front"].pose or not reports["front"].pose.detected:
            raise ValueError(
                "No human body detected in the front photograph. " + " ".join(reports["front"].guidance)
            )
        if not allow_soft_warnings and not val_resp.all_passed:
            all_issues = [f"[{v}] {iss}" for v, r in reports.items() for iss in r.issues]
            raise ValueError("Image validation failed: " + " | ".join(all_issues))

        recon = self.reconstructor.reconstruct(
            front=reports["front"],
            side=reports["side"],
            back=reports["back"],
        )

        slug = f"avatar_{uuid.uuid4().hex[:10]}"
        out_dir = self.settings.resolve_path(self.settings.avatars_dir) / slug
        target_h_m = (target_height_cm / 100.0) if (target_height_cm and target_height_cm > 80) else None
        mesh_res = process_and_export_avatar_mesh(
            vertices=recon.vertices,
            faces=recon.faces,
            output_dir=out_dir,
            avatar_slug=slug,
            bone_heads=recon.bone_heads,
            target_height_m=target_h_m,
        )

        # Update height measurement if calibrated to user height
        measurements = dict(recon.measurements)
        if target_h_m is not None:
            measurements["height_cm"] = round(target_height_cm, 1)  # type: ignore[arg-type]

        rel_glb = mesh_res["glb_path"].relative_to(PROJECT_ROOT).as_posix()
        rel_obj = mesh_res["obj_path"].relative_to(PROJECT_ROOT).as_posix()

        metadata = {
            "phenotypes": recon.phenotypes,
            "fit_metrics": recon.fit_metrics,
            "vertex_count": mesh_res["vertex_count"],
            "face_count": mesh_res["face_count"],
            "dimensions_m": mesh_res["dimensions_m"],
            "garment_mounts": mesh_res["garment_mounts"],
            "validation": {k: v.model_dump() for k, v in val_resp.views.items()},
            "transparency_note": recon.transparency_note,
        }

        owner_id = user.id if user is not None else self._ensure_guest_user(db).id
        rec = AvatarRecord(
            user_id=owner_id,
            name=avatar_name.strip() or "My 3D Avatar",
            model_backend="anny-multiview-v1",
            glb_path=rel_glb,
            obj_path=rel_obj,
            measurements_json=json.dumps(measurements),
            reconstruction_confidence=recon.confidence,
            metadata_json=json.dumps(metadata),
        )
        db.add(rec)
        db.commit()
        db.refresh(rec)
        return avatar_to_out(rec), val_resp

    @staticmethod
    def _ensure_guest_user(db: Session) -> User:
        guest = db.scalar(select(User).where(User.username == "guest_studio"))
        if guest is None:
            from backend.authentication.security import hash_password

            guest = User(
                email="guest@tryon.local",
                username="guest_studio",
                full_name="Studio Guest",
                hashed_password=hash_password(uuid.uuid4().hex),
            )
            db.add(guest)
            db.commit()
            db.refresh(guest)
        return guest

    def list_avatars(self, db: Session, user: Optional[User]) -> List[AvatarOut]:
        if user is not None:
            rows = db.scalars(
                select(AvatarRecord)
                .where(AvatarRecord.user_id == user.id)
                .order_by(AvatarRecord.created_at.desc())
            ).all()
        else:
            guest = db.scalar(select(User).where(User.username == "guest_studio"))
            if guest is None:
                return []
            rows = db.scalars(
                select(AvatarRecord)
                .where(AvatarRecord.user_id == guest.id)
                .order_by(AvatarRecord.created_at.desc())
            ).all()
        return [avatar_to_out(r) for r in rows]


_avatar_service: Optional[AvatarService] = None


def get_avatar_service() -> AvatarService:
    global _avatar_service
    if _avatar_service is None:
        _avatar_service = AvatarService()
    return _avatar_service
