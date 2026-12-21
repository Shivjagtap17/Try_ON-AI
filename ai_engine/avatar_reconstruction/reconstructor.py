"""Multi-view 3D human body shape & pose reconstruction using Anny (Apache 2.0)."""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

from ai_engine.human_segmentation.validator import ViewValidationReport
from backend.core.config import get_settings

logger = logging.getLogger(__name__)


@dataclass
class ReconstructionOutput:
    vertices: np.ndarray  # (V, 3) Z-up meters
    faces: np.ndarray  # (F, 3)
    bone_heads: Dict[str, List[float]]
    phenotypes: Dict[str, float]
    measurements: Dict[str, float]
    confidence: float
    fit_metrics: Dict[str, float]
    transparency_note: str


# Mapping from MediaPipe 33-landmark index -> Anny bone label candidates
MP_TO_ANNY_BONE_CANDIDATES: Dict[int, List[str]] = {
    0: ["head", "neck02", "neck01"],
    11: ["upperarm.L", "clavicle.L", "shoulder01.L"],
    12: ["upperarm.R", "clavicle.R", "shoulder01.R"],
    13: ["lowerarm.L", "forearm.L"],
    14: ["lowerarm.R", "forearm.R"],
    15: ["hand.L", "wrist.L"],
    16: ["hand.R", "wrist.R"],
    23: ["thigh.L", "upperleg.L"],
    24: ["thigh.R", "upperleg.R"],
    25: ["shin.L", "lowerleg.L", "calf.L"],
    26: ["shin.R", "lowerleg.R", "calf.R"],
    27: ["foot.L", "ankle.L"],
    28: ["foot.R", "ankle.R"],
}


class MultiViewBodyReconstructor:
    """Fits an Anny parametric human body model to front, side, and back photographs."""

    def __init__(self) -> None:
        settings = get_settings()
        os.environ.setdefault("ANNY_CACHE_DIR", str(settings.resolve_path(settings.anny_cache_dir)))
        import anny

        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        self.model = anny.Anny(skinning_method="lbs").to(device=self.device, dtype=torch.float32)
        self.model.eval()
        self.anthropometry = anny.Anthropometry(self.model)
        self.bone_map = self._build_bone_map()
        self.faces_np = self.model.faces.detach().cpu().numpy()

    def _build_bone_map(self) -> Dict[int, int]:
        labels = list(getattr(self.model, "bone_labels", []))
        resolved: Dict[int, int] = {}
        for mp_idx, candidates in MP_TO_ANNY_BONE_CANDIDATES.items():
            for cand in candidates:
                if cand in labels:
                    resolved[mp_idx] = labels.index(cand)
                    break
        return resolved

    @staticmethod
    def _extract_view_targets(
        report: ViewValidationReport,
        mp_indices: List[int],
        device: torch.device,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Extract normalized 2D landmark targets (in [0, 1] relative to body height) and weights."""
        if report.pose is None or not report.pose.detected:
            z = torch.zeros((len(mp_indices), 2), device=device)
            w = torch.zeros((len(mp_indices),), device=device)
            s = torch.zeros((12,), device=device)
            return z, w, s

        lm = report.pose.landmarks_2d
        # Normalize 2D coordinates relative to body bounding box (center X, top-to-ankle Y)
        top_y = float(min(lm[0, 1], lm[11, 1], lm[12, 1]))
        bot_y = float(max(lm[27, 1], lm[28, 1]))
        h = max(0.05, bot_y - top_y)
        cx = 0.5 * float(lm[23, 0] + lm[24, 0])

        pts = []
        wts = []
        for idx in mp_indices:
            x_rel = (float(lm[idx, 0]) - cx) / h
            y_rel = (bot_y - float(lm[idx, 1])) / h  # 0 at ankles, ~1 at head
            vis = float(lm[idx, 2])
            pts.append([x_rel, y_rel])
            wts.append(vis if vis > 0.3 else 0.0)

        sil = (
            torch.tensor(report.segmentation.slice_widths_norm, dtype=torch.float32, device=device)
            if report.segmentation is not None
            else torch.zeros((12,), dtype=torch.float32, device=device)
        )
        return (
            torch.tensor(pts, dtype=torch.float32, device=device),
            torch.tensor(wts, dtype=torch.float32, device=device),
            sil,
        )

    @staticmethod
    def _differentiable_slice_widths(
        verts: torch.Tensor,
        axis_coord: int,
        num_slices: int = 12,
    ) -> torch.Tensor:
        """Compute smooth normalized horizontal span across 12 vertical Z-slices of Anny vertices."""
        z = verts[:, 2]
        z_min = z.min()
        z_max = z.max()
        height = torch.clamp(z_max - z_min, min=0.3)
        z_norm = (z - z_min) / height  # 0 (feet) .. 1 (head)
        coord = verts[:, axis_coord]

        widths = []
        # Top-to-bottom order matches segmentation.slice_widths_norm (0=head, 11=feet)
        for i in range(num_slices):
            center = 1.0 - (i + 0.5) / num_slices
            w = torch.exp(-0.5 * ((z_norm - center) / (0.6 / num_slices)) ** 2)
            w_sum = torch.clamp(w.sum(), min=1e-4)
            mean_c = (w * coord).sum() / w_sum
            std_c = torch.sqrt(torch.clamp((w * (coord - mean_c) ** 2).sum() / w_sum, min=1e-8))
            # ~3.2 * std approximates full slice span smoothly and differentiably
            widths.append((3.2 * std_c) / height)
        return torch.stack(widths)

    def reconstruct(
        self,
        front: ViewValidationReport,
        side: ViewValidationReport,
        back: ViewValidationReport,
        iterations: int = 110,
    ) -> ReconstructionOutput:
        """Optimize Anny phenotype parameters against front, side, and back observations."""
        mp_indices = sorted(self.bone_map.keys())
        anny_bone_indices = torch.tensor(
            [self.bone_map[i] for i in mp_indices], dtype=torch.long, device=self.device
        )

        f_pts, f_wts, f_sil = self._extract_view_targets(front, mp_indices, self.device)
        s_pts, s_wts, s_sil = self._extract_view_targets(side, mp_indices, self.device)
        b_pts, b_wts, _ = self._extract_view_targets(back, mp_indices, self.device)

        # Infer side facing sign (+1 or -1) from MediaPipe nose vs ear X on side view
        side_sign = 1.0
        if side.pose is not None and side.pose.detected:
            nose_x = float(side.pose.landmarks_2d[0, 0])
            ear_x = 0.5 * float(side.pose.landmarks_2d[7, 0] + side.pose.landmarks_2d[8, 0])
            side_sign = 1.0 if nose_x >= ear_x else -1.0

        # Learnable unconstrained logits -> sigmoid into valid Anny ranges
        # Phenotypes: gender, age (adult [0.42, 0.90]), muscle, weight, height, proportions
        raw_gender = torch.tensor(0.0, device=self.device, requires_grad=True)
        raw_age = torch.tensor(0.3, device=self.device, requires_grad=True)
        raw_muscle = torch.tensor(0.0, device=self.device, requires_grad=True)
        raw_weight = torch.tensor(0.0, device=self.device, requires_grad=True)
        raw_height = torch.tensor(0.0, device=self.device, requires_grad=True)
        raw_props = torch.tensor(0.0, device=self.device, requires_grad=True)

        optimizer = torch.optim.Adam(
            [raw_gender, raw_age, raw_muscle, raw_weight, raw_height, raw_props], lr=0.06
        )

        # Only use torso/hip/thigh slices (indices 2..9) for silhouette width loss to ignore arm pose variance
        sil_slice_mask = torch.zeros((12,), dtype=torch.float32, device=self.device)
        sil_slice_mask[2:10] = 1.0

        last_lm_loss = 0.0
        last_sil_loss = 0.0

        for _ in range(iterations):
            optimizer.zero_grad()
            phens = {
                "gender": torch.sigmoid(raw_gender),
                "age": 0.42 + 0.48 * torch.sigmoid(raw_age),
                "muscle": torch.sigmoid(raw_muscle),
                "weight": torch.sigmoid(raw_weight),
                "height": torch.sigmoid(raw_height),
                "proportions": torch.sigmoid(raw_props),
            }
            out = self.model(phenotype_kwargs=phens)
            verts = out["vertices"][0]  # (V, 3) Z-up
            bones = out["bone_poses"][0, anny_bone_indices, :3, 3]  # (K, 3)

            z_min = verts[:, 2].min()
            z_max = verts[:, 2].max()
            body_h = torch.clamp(z_max - z_min, min=0.3)

            # Normalize 3D bones relative to body height and ankle baseline
            ankle_z = 0.5 * (bones[-2, 2] + bones[-1, 2])
            bones_norm_x = bones[:, 0] / body_h
            bones_norm_y = (bones[:, 1] * side_sign) / body_h
            bones_norm_z = (bones[:, 2] - ankle_z) / body_h

            # Front projection: (+X, Z)
            pred_front = torch.stack([bones_norm_x, bones_norm_z], dim=-1)
            # Back projection: (-X, Z)
            pred_back = torch.stack([-bones_norm_x, bones_norm_z], dim=-1)
            # Side projection: (side_sign * Y, Z)
            pred_side = torch.stack([bones_norm_y, bones_norm_z], dim=-1)

            loss_f = (f_wts.unsqueeze(-1) * (pred_front - f_pts) ** 2).sum() / torch.clamp(f_wts.sum(), min=1.0)
            loss_b = (b_wts.unsqueeze(-1) * (pred_back - b_pts) ** 2).sum() / torch.clamp(b_wts.sum(), min=1.0)
            loss_s = (s_wts.unsqueeze(-1) * (pred_side - s_pts) ** 2).sum() / torch.clamp(s_wts.sum(), min=1.0)
            lm_loss = loss_f + loss_b + 0.8 * loss_s

            # Silhouette width profile loss (front X-span, side Y-span)
            sil_loss = torch.tensor(0.0, device=self.device)
            if f_sil.sum() > 0.1:
                pred_f_w = self._differentiable_slice_widths(verts, axis_coord=0)
                sil_loss = sil_loss + (sil_slice_mask * (pred_f_w - f_sil) ** 2).mean()
            if s_sil.sum() > 0.1:
                pred_s_w = self._differentiable_slice_widths(verts, axis_coord=1)
                sil_loss = sil_loss + (sil_slice_mask * (pred_s_w - s_sil) ** 2).mean()

            # Mild prior keeping parameters balanced unless evidence pulls them
            reg_loss = 0.004 * (
                raw_gender ** 2 + raw_age ** 2 + raw_muscle ** 2 + raw_weight ** 2 + raw_height ** 2 + raw_props ** 2
            )

            total_loss = lm_loss + 1.8 * sil_loss + reg_loss
            total_loss.backward()
            optimizer.step()

            last_lm_loss = float(lm_loss.detach().cpu())
            last_sil_loss = float(sil_loss.detach().cpu())

        with torch.inference_mode():
            final_phens = {
                "gender": float(torch.sigmoid(raw_gender).cpu()),
                "age": float((0.42 + 0.48 * torch.sigmoid(raw_age)).cpu()),
                "muscle": float(torch.sigmoid(raw_muscle).cpu()),
                "weight": float(torch.sigmoid(raw_weight).cpu()),
                "height": float(torch.sigmoid(raw_height).cpu()),
                "proportions": float(torch.sigmoid(raw_props).cpu()),
            }
            out = self.model(phenotype_kwargs={k: torch.tensor([v], device=self.device) for k, v in final_phens.items()})
            verts_t = out["vertices"]
            anth = self.anthropometry(verts_t)

            verts_np = verts_t[0].detach().cpu().numpy()
            bones_np = out["bone_poses"][0, :, :3, 3].detach().cpu().numpy()
            bone_labels = list(getattr(self.model, "bone_labels", []))
            bone_dict = {
                label: bones_np[i].tolist()
                for i, label in enumerate(bone_labels)
                if label in {
                    "pelvis", "spine01", "spine02", "spine03", "neck01", "head",
                    "upperarm.L", "upperarm.R", "lowerarm.L", "lowerarm.R",
                    "thigh.L", "thigh.R", "shin.L", "shin.R", "foot.L", "foot.R",
                }
            }

            # Compute shoulder & hip widths directly from bone joints (meters -> cm)
            shoulder_w_cm = 0.0
            hip_w_cm = 0.0
            if "upperarm.L" in bone_dict and "upperarm.R" in bone_dict:
                shoulder_w_cm = float(
                    np.linalg.norm(np.array(bone_dict["upperarm.L"]) - np.array(bone_dict["upperarm.R"])) * 100.0
                )
            if "thigh.L" in bone_dict and "thigh.R" in bone_dict:
                hip_w_cm = float(
                    np.linalg.norm(np.array(bone_dict["thigh.L"]) - np.array(bone_dict["thigh.R"])) * 100.0
                )

            measurements = {
                "height_cm": round(float(anth["height"][0].cpu()) * 100.0, 1),
                "waist_circumference_cm": round(float(anth["waist_circumference"][0].cpu()) * 100.0, 1),
                "shoulder_width_cm": round(shoulder_w_cm, 1),
                "hip_width_cm": round(hip_w_cm, 1),
                "estimated_mass_kg": round(float(anth["mass"][0].cpu()), 1),
                "bmi": round(float(anth["bmi"][0].cpu()), 1),
            }

        view_mean_score = float(np.mean([front.score, side.score, back.score]))
        fit_penalty = min(0.45, last_lm_loss * 1.5 + last_sil_loss * 2.5)
        confidence = max(0.25, min(0.98, round(view_mean_score * (1.0 - fit_penalty), 3)))

        return ReconstructionOutput(
            vertices=verts_np,
            faces=self.faces_np,
            bone_heads=bone_dict,
            phenotypes={k: round(v, 4) for k, v in final_phens.items()},
            measurements=measurements,
            confidence=confidence,
            fit_metrics={
                "landmark_mse": round(last_lm_loss, 5),
                "silhouette_mse": round(last_sil_loss, 5),
                "mean_view_quality": round(view_mean_score, 3),
            },
            transparency_note=(
                "Parametric Anny (Apache 2.0) body shape fitted via multi-view 2D landmarks and "
                "silhouette width profiles from front, side, and back photos (not a raw 3D depth scan)."
            ),
        )
