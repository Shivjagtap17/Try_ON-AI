"""Unit and integration tests for Phase C: 3D Avatar Generation & MGN Inspector."""

from __future__ import annotations

import io
import os
import shutil
from pathlib import Path

import cv2
import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("ANNY_CACHE_DIR", str(Path(__file__).resolve().parents[1] / ".cache" / "anny"))

from ai_engine.avatar_reconstruction.reconstructor import MultiViewBodyReconstructor  # noqa: E402
from ai_engine.human_segmentation.segmenter import HumanSegmenter  # noqa: E402
from ai_engine.human_segmentation.validator import validate_body_view  # noqa: E402
from ai_engine.mesh_processing.processor import process_and_export_avatar_mesh  # noqa: E402
from ai_engine.pose_estimation.pose import HumanPoseEstimator  # noqa: E402
from backend.main import app  # noqa: E402
from database.models import AvatarRecord, SessionLocal  # noqa: E402
from datasets.mgn_inspector import export_mgn_subject_glbs, list_mgn_subjects  # noqa: E402


def _render_synthetic_human_views() -> dict[str, bytes]:
    """Render front, side, and back shaded projections of a human mesh onto studio images."""
    recon = MultiViewBodyReconstructor()
    with np.errstate(all="ignore"):
        out = recon.model()
    verts = out["vertices"][0].detach().cpu().numpy()  # (V, 3) Z-up
    faces = recon.faces_np

    def render_angle(axis_x: int, flip_x: float = 1.0) -> bytes:
        w, h = 480, 640
        canvas = np.full((h, w, 3), 235, dtype=np.uint8)
        z_min, z_max = float(verts[:, 2].min()), float(verts[:, 2].max())
        bh = max(0.5, z_max - z_min)
        scale = (h * 0.78) / bh

        px = (verts[:, axis_x] * flip_x * scale + w * 0.5).astype(np.int32)
        py = (h * 0.89 - (verts[:, 2] - z_min) * scale).astype(np.int32)

        # Depth-sort faces back-to-front for clean shaded silhouette
        depth_axis = 1 if axis_x == 0 else 0
        depth_sign = 1.0 if (axis_x == 0 and flip_x > 0) else -1.0
        face_depth = np.mean(verts[faces, depth_axis], axis=1) * depth_sign
        order = np.argsort(face_depth)
        for fi in order[::2]:  # fast painter rendering
            pts = np.stack([px[faces[fi]], py[faces[fi]]], axis=1)
            v0, v1, v2 = verts[faces[fi]]
            n = np.cross(v1 - v0, v2 - v0)
            n_norm = np.linalg.norm(n) + 1e-8
            shade = int(115 + 95 * abs(n[depth_axis] / n_norm))
            cv2.fillConvexPoly(canvas, pts, (shade - 25, shade - 10, min(255, shade + 10)))

        buf = io.BytesIO()
        Image.fromarray(canvas).save(buf, format="JPEG", quality=92)
        return buf.getvalue()

    return {
        "front": render_angle(axis_x=0, flip_x=1.0),
        "side": render_angle(axis_x=1, flip_x=1.0),
        "back": render_angle(axis_x=0, flip_x=-1.0),
    }


def test_mesh_processor_normalizes_floor_and_exports_glb_obj(tmp_path: Path) -> None:
    recon = MultiViewBodyReconstructor()
    out = recon.model()
    verts = out["vertices"][0].detach().cpu().numpy()
    res = process_and_export_avatar_mesh(
        vertices=verts,
        faces=recon.faces_np,
        output_dir=tmp_path,
        avatar_slug="unit_avatar",
        bone_heads={"pelvis": [0.0, 0.0, 0.9]},
        target_height_m=1.80,
    )
    assert res["glb_path"].exists()
    assert res["obj_path"].exists()
    assert res["mounts_path"].exists()
    assert abs(res["dimensions_m"]["height"] - 1.80) < 0.02
    assert res["vertex_count"] == verts.shape[0]


def test_mgn_inspector_and_export() -> None:
    subs = list_mgn_subjects(limit_per_part=2)
    assert len(subs) > 0
    first = subs[0]
    manifest = export_mgn_subject_glbs(first.part, first.subject_id)
    assert manifest["subject_id"] == first.subject_id
    assert len(manifest["garment_glb_urls"]) > 0


def test_multiview_validation_and_avatar_api() -> None:
    views = _render_synthetic_human_views()
    pose = HumanPoseEstimator()
    seg = HumanSegmenter()

    front_img = Image.open(io.BytesIO(views["front"]))
    rep = validate_body_view(front_img, "front", pose, seg)
    assert rep.resolution == (480, 640)
    assert rep.foreground_ratio > 0.05

    created_id = None
    glb_rel = None
    with TestClient(app) as client:
        # 1. Validation endpoint
        val_res = client.post(
            "/api/avatar/validate",
            files={
                "front": ("front.jpg", io.BytesIO(views["front"]), "image/jpeg"),
                "side": ("side.jpg", io.BytesIO(views["side"]), "image/jpeg"),
                "back": ("back.jpg", io.BytesIO(views["back"]), "image/jpeg"),
            },
        )
        assert val_res.status_code == 200
        assert set(val_res.json()["views"].keys()) == {"front", "side", "back"}

        # 2. Generate 3D Avatar endpoint (if MediaPipe detected pose on synthetic render)
        if rep.pose and rep.pose.detected:
            gen_res = client.post(
                "/api/avatar/generate",
                data={"name": "Pytest Avatar", "target_height_cm": "176", "allow_warnings": "true"},
                files={
                    "front": ("front.jpg", io.BytesIO(views["front"]), "image/jpeg"),
                    "side": ("side.jpg", io.BytesIO(views["side"]), "image/jpeg"),
                    "back": ("back.jpg", io.BytesIO(views["back"]), "image/jpeg"),
                },
            )
            assert gen_res.status_code == 201
            av = gen_res.json()
            created_id = av["id"]
            assert av["measurements"]["height_cm"] == 176.0
            assert client.get(av["glb_url"]).status_code == 200
            assert client.get(av["obj_url"]).status_code == 200

            list_res = client.get("/api/avatar/list")
            assert list_res.status_code == 200
            assert any(item["id"] == created_id for item in list_res.json())

        # 3. MGN endpoints
        mgn_list = client.get("/api/avatar/mgn/subjects?limit_per_part=2")
        assert mgn_list.status_code == 200
        assert len(mgn_list.json()) > 0
        sub0 = mgn_list.json()[0]
        mgn_exp = client.post(f"/api/avatar/mgn/export/{sub0['part']}/{sub0['subject_id']}")
        assert mgn_exp.status_code == 200
        garment_urls = list(mgn_exp.json()["garment_glb_urls"].values())
        assert len(garment_urls) > 0
        assert client.get(garment_urls[0]).status_code == 200

    # Clean up created pytest avatar record & files
    if created_id is not None:
        db = SessionLocal()
        try:
            rec = db.get(AvatarRecord, created_id)
            if rec is not None:
                glb_rel = Path(rec.glb_path).parent
                db.delete(rec)
                db.commit()
        finally:
            db.close()
        if glb_rel and glb_rel.exists():
            shutil.rmtree(glb_rel, ignore_errors=True)
