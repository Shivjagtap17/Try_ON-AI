"""Multi-Garment Network (MGN) 3D Dataset Inspector & Modular GLB Converter.

IMPORTANT LICENSING NOTE:
The Multi-Garment Network Digital Wardrobe dataset is distributed strictly for
non-commercial scientific research and educational inspection (Max-Planck-Gesellschaft).
This adapter keeps MGN assets isolated from commercial avatar generation paths and
preserves body meshes and garment meshes as separate 3D entities.
"""

from __future__ import annotations

import json
import pickle
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import trimesh
from PIL import Image

from backend.core.config import PROJECT_ROOT, get_settings

GARMENT_MESH_NAMES = [
    "Pants.obj",
    "ShortPants.obj",
    "ShirtNoCoat.obj",
    "TShirtNoCoat.obj",
    "LongCoat.obj",
]

GARMENT_COLORS_RGBA: Dict[str, List[int]] = {
    "Pants": [42, 54, 78, 255],
    "ShortPants": [68, 86, 114, 255],
    "ShirtNoCoat": [210, 214, 224, 255],
    "TShirtNoCoat": [180, 198, 220, 255],
    "LongCoat": [84, 64, 54, 255],
}


@dataclass
class MGNSubjectSummary:
    part: str
    subject_id: str
    gender: str
    betas: List[float]
    garments: List[str]
    has_scan: bool
    has_smpl_registered: bool
    has_textures: bool
    has_segmentation: bool
    scan_label_counts: Dict[str, int]
    license_notice: str = "Non-commercial research inspection only (MGN / Max-Planck-Gesellschaft)"


def _read_registration(pkl_path: Path) -> Dict[str, Any]:
    with open(pkl_path, "rb") as f:
        data = pickle.load(f, encoding="latin1")
    return {
        "gender": str(data.get("gender", "neutral")),
        "betas": [round(float(x), 4) for x in np.asarray(data.get("betas", [])).tolist()],
        "pose_dim": int(np.asarray(data.get("pose", [])).size),
        "trans": [round(float(x), 4) for x in np.asarray(data.get("trans", [])).tolist()],
    }


def _load_obj_manual(obj_path: Path, texture_path: Optional[Path] = None, fallback_rgba: Optional[List[int]] = None) -> trimesh.Trimesh:
    """Load an MGN OBJ mesh safely via Trimesh and attach texture or clean PBR color."""
    loaded = trimesh.load(str(obj_path), process=False, force="mesh")
    if isinstance(loaded, trimesh.Scene):
        meshes = [g for g in loaded.geometry.values() if isinstance(g, trimesh.Trimesh)]
        mesh = trimesh.util.concatenate(meshes) if meshes else trimesh.Trimesh()
    else:
        mesh = loaded

    if texture_path is not None and texture_path.exists() and hasattr(mesh.visual, "uv") and mesh.visual.uv is not None:
        try:
            with Image.open(texture_path) as im:
                tex_img = im.convert("RGB")
                # Downscale 2048x2048 texture to 1024x1024 for fast browser WebGL rendering
                tex_img = tex_img.resize((1024, 1024), Image.Resampling.BILINEAR)
            material = trimesh.visual.material.PBRMaterial(
                baseColorTexture=tex_img,
                metallicFactor=0.0,
                roughnessFactor=0.82,
            )
            mesh.visual = trimesh.visual.TextureVisuals(uv=mesh.visual.uv, material=material)
        except Exception:
            if fallback_rgba is not None:
                mesh.visual = trimesh.visual.ColorVisuals(mesh=mesh, face_colors=fallback_rgba)
    elif fallback_rgba is not None:
        mesh.visual = trimesh.visual.ColorVisuals(mesh=mesh, face_colors=fallback_rgba)

    mesh.fix_normals()
    return mesh


def list_mgn_subjects(limit_per_part: int = 25) -> List[MGNSubjectSummary]:
    """Inspect Part 1 and Part 2 MGN directories on disk without loading meshes into RAM."""
    settings = get_settings()
    summaries: List[MGNSubjectSummary] = []

    for part_name, root_dir in [
        ("part1", settings.resolve_path(settings.mgn_part1_dir)),
        ("part2", settings.resolve_path(settings.mgn_part2_dir)),
    ]:
        if not root_dir.exists():
            continue
        dirs = sorted([d for d in root_dir.iterdir() if d.is_dir()])[:limit_per_part]
        for sub_dir in dirs:
            reg_path = sub_dir / "registration.pkl"
            reg = _read_registration(reg_path) if reg_path.exists() else {"gender": "neutral", "betas": []}
            garments = [
                g.replace(".obj", "") for g in GARMENT_MESH_NAMES if (sub_dir / g).exists()
            ]
            label_counts: Dict[str, int] = {}
            lbl_path = sub_dir / "scan_labels.npy"
            if lbl_path.exists():
                arr = np.load(lbl_path, allow_pickle=False)
                vals, cnts = np.unique(arr.astype(int), return_counts=True)
                label_counts = {str(int(v)): int(c) for v, c in zip(vals, cnts)}

            summaries.append(
                MGNSubjectSummary(
                    part=part_name,
                    subject_id=sub_dir.name,
                    gender=reg["gender"],
                    betas=reg["betas"],
                    garments=garments,
                    has_scan=(sub_dir / "scan.obj").exists(),
                    has_smpl_registered=(sub_dir / "smpl_registered.obj").exists(),
                    has_textures=(sub_dir / "multi_tex.jpg").exists(),
                    has_segmentation=(sub_dir / "segmentation.png").exists(),
                    scan_label_counts=label_counts,
                )
            )
    return summaries


def export_mgn_subject_glbs(part: str, subject_id: str) -> Dict[str, Any]:
    """Convert a MGN subject's body mesh and garment meshes into separate floor-aligned GLB assets."""
    settings = get_settings()
    base_dir = (
        settings.resolve_path(settings.mgn_part1_dir)
        if part == "part1"
        else settings.resolve_path(settings.mgn_part2_dir)
    )
    sub_dir = base_dir / subject_id
    if not sub_dir.exists():
        raise FileNotFoundError(f"MGN subject not found: {part}/{subject_id}")

    out_dir = settings.resolve_path(settings.garments_dir) / "mgn_preview" / f"{part}_{subject_id}"
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "manifest.json"
    if manifest_path.exists():
        return json.loads(manifest_path.read_text(encoding="utf-8"))

    # Determine shared world alignment from smpl_registered.obj or combined garments
    ref_y_min = 0.0
    ref_center_xz = np.array([0.0, 0.0], dtype=np.float64)

    body_obj = sub_dir / "smpl_registered.obj"
    reg_tex = sub_dir / "registered_tex.jpg"
    multi_tex = sub_dir / "multi_tex.jpg"

    loaded_garments: Dict[str, trimesh.Trimesh] = {}
    for gname in GARMENT_MESH_NAMES:
        gpath = sub_dir / gname
        if gpath.exists():
            key = gname.replace(".obj", "")
            loaded_garments[key] = _load_obj_manual(
                gpath,
                texture_path=multi_tex if multi_tex.exists() else None,
                fallback_rgba=GARMENT_COLORS_RGBA.get(key, [160, 170, 190, 255]),
            )

    body_mesh: Optional[trimesh.Trimesh] = None
    if body_obj.exists():
        body_mesh = _load_obj_manual(
            body_obj,
            texture_path=reg_tex if reg_tex.exists() else None,
            fallback_rgba=[198, 168, 146, 255],
        )
        bounds = body_mesh.bounds
        ref_y_min = float(bounds[0, 1])
        ref_center_xz = np.array(
            [(bounds[0, 0] + bounds[1, 0]) / 2.0, (bounds[0, 2] + bounds[1, 2]) / 2.0]
        )
    elif loaded_garments:
        all_v = np.vstack([m.vertices for m in loaded_garments.values()])
        ref_y_min = float(np.min(all_v[:, 1]))
        ref_center_xz = np.array(
            [
                (np.min(all_v[:, 0]) + np.max(all_v[:, 0])) / 2.0,
                (np.min(all_v[:, 2]) + np.max(all_v[:, 2])) / 2.0,
            ]
        )

    shift = np.array([-ref_center_xz[0], -ref_y_min, -ref_center_xz[1]], dtype=np.float64)

    body_url: Optional[str] = None
    if body_mesh is not None:
        body_mesh.apply_translation(shift)
        body_glb = out_dir / "body.glb"
        body_mesh.export(str(body_glb))
        body_url = f"/media/garments/mgn_preview/{part}_{subject_id}/body.glb"

    garment_urls: Dict[str, str] = {}
    for key, gmesh in loaded_garments.items():
        gmesh.apply_translation(shift)
        g_glb = out_dir / f"{key}.glb"
        gmesh.export(str(g_glb))
        garment_urls[key] = f"/media/garments/mgn_preview/{part}_{subject_id}/{key}.glb"

    reg = _read_registration(sub_dir / "registration.pkl") if (sub_dir / "registration.pkl").exists() else {}
    manifest = {
        "part": part,
        "subject_id": subject_id,
        "body_glb_url": body_url,
        "garment_glb_urls": garment_urls,
        "registration": reg,
        "license_notice": "Multi-Garment Network Digital Wardrobe — Non-Commercial Research Use Only",
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest
