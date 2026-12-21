"""Mesh processing: triangulation, floor alignment, metric scaling, normals, GLB/OBJ export, and garment mount points."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import trimesh


def quads_to_triangles(faces: np.ndarray) -> np.ndarray:
    """Convert (F, 4) quad faces or mixed faces into clean (T, 3) triangle indices."""
    arr = np.asarray(faces, dtype=np.int64)
    if arr.ndim == 2 and arr.shape[1] == 3:
        return arr
    if arr.ndim == 2 and arr.shape[1] == 4:
        tris = []
        for f in arr:
            if f[3] < 0 or f[3] == f[2]:
                tris.append([f[0], f[1], f[2]])
            else:
                tris.append([f[0], f[1], f[2]])
                tris.append([f[0], f[2], f[3]])
        return np.asarray(tris, dtype=np.int64)
    raise ValueError(f"Unsupported face array shape: {arr.shape}")


def process_and_export_avatar_mesh(
    vertices: np.ndarray,
    faces: np.ndarray,
    output_dir: Path,
    avatar_slug: str,
    skin_rgba: Optional[list[int]] = None,
    bone_heads: Optional[Dict[str, list[float]]] = None,
    target_height_m: Optional[float] = None,
) -> Dict[str, Any]:
    """Normalize avatar mesh orientation/scale, export GLB & OBJ, and compute garment mount anchors."""
    output_dir.mkdir(parents=True, exist_ok=True)

    verts = np.asarray(vertices, dtype=np.float64).copy()
    tri_faces = quads_to_triangles(faces)

    # Anny uses Z-up or Y-up depending on coordinate convention — ensure Y is vertical up!
    # Check bounding box extents along Y vs Z; if Z span >> Y span, rotate -90 deg around X (Z-up -> Y-up)
    extents = np.ptp(verts, axis=0)
    z_up_converted = False
    if extents[2] > extents[1] * 1.2:
        # Convert Z-up (x, y, z) -> Y-up (x, z, -y)
        verts = np.stack([verts[:, 0], verts[:, 2], -verts[:, 1]], axis=1)
        z_up_converted = True

    if target_height_m and target_height_m > 0.5:
        curr_h = float(np.max(verts[:, 1]) - np.min(verts[:, 1]))
        if curr_h > 0.2:
            verts *= target_height_m / curr_h

    # Center X/Z at origin and align lowest foot vertex to floor Y = 0
    x_center = 0.5 * (np.min(verts[:, 0]) + np.max(verts[:, 0]))
    z_center = 0.5 * (np.min(verts[:, 2]) + np.max(verts[:, 2]))
    y_min = float(np.min(verts[:, 1]))
    shift = np.array([-x_center, -y_min, -z_center], dtype=np.float64)
    verts += shift

    mesh = trimesh.Trimesh(vertices=verts, faces=tri_faces, process=False)
    mesh.fix_normals()

    rgba = skin_rgba or [214, 178, 152, 255]
    material = trimesh.visual.material.PBRMaterial(
        baseColorFactor=[rgba[0] / 255.0, rgba[1] / 255.0, rgba[2] / 255.0, 1.0],
        metallicFactor=0.0,
        roughnessFactor=0.72,
    )
    mesh.visual = trimesh.visual.TextureVisuals(material=material)

    glb_path = output_dir / f"{avatar_slug}.glb"
    obj_path = output_dir / f"{avatar_slug}.obj"
    mesh.export(str(glb_path))
    mesh.export(str(obj_path))

    bounds = mesh.bounds
    height_m = float(bounds[1, 1] - bounds[0, 1])
    width_m = float(bounds[1, 0] - bounds[0, 0])
    depth_m = float(bounds[1, 2] - bounds[0, 2])

    # Transform bone_heads into the same normalized Y-up space for Phase 3 garment alignment
    transformed_bones: Dict[str, list[float]] = {}
    if bone_heads:
        scale_factor = 1.0
        if target_height_m and target_height_m > 0.5:
            # scale was already applied above; recompute ratio from original vertices
            orig = np.asarray(vertices, dtype=np.float64)
            if z_up_converted:
                orig = np.stack([orig[:, 0], orig[:, 2], -orig[:, 1]], axis=1)
            orig_h = float(np.max(orig[:, 1]) - np.min(orig[:, 1]))
            if orig_h > 0.2:
                scale_factor = target_height_m / orig_h

        for bname, pos in bone_heads.items():
            bp = np.asarray(pos, dtype=np.float64)
            if z_up_converted:
                bp = np.array([bp[0], bp[2], -bp[1]], dtype=np.float64)
            bp = bp * scale_factor + shift
            transformed_bones[bname] = [round(float(bp[0]), 4), round(float(bp[1]), 4), round(float(bp[2]), 4)]

    garment_mounts = {
        "architecture_version": "1.0",
        "entity_separation": "avatar_and_garment_meshes_decoupled",
        "coordinate_system": "Y-up meters, floor Y=0",
        "bounding_box_m": {
            "width": round(width_m, 4),
            "height": round(height_m, 4),
            "depth": round(depth_m, 4),
        },
        "anchor_joints": transformed_bones,
        "ready_for_future_fitting": [
            "3d_garment_loading",
            "garment_to_body_alignment",
            "body_aware_garment_deformation",
            "collision_detection",
            "cloth_simulation",
        ],
    }
    meta_path = output_dir / f"{avatar_slug}_mounts.json"
    meta_path.write_text(json.dumps(garment_mounts, indent=2), encoding="utf-8")

    return {
        "glb_path": glb_path,
        "obj_path": obj_path,
        "mounts_path": meta_path,
        "vertex_count": int(len(mesh.vertices)),
        "face_count": int(len(mesh.faces)),
        "dimensions_m": garment_mounts["bounding_box_m"],
        "garment_mounts": garment_mounts,
    }
