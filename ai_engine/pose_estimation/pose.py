"""Human pose estimation using MediaPipe PoseLandmarker (Tasks API)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
from PIL import Image

from backend.core.config import get_settings

# Key MediaPipe 33-landmark indices
LANDMARK_NAMES: Dict[int, str] = {
    0: "nose",
    7: "left_ear",
    8: "right_ear",
    11: "left_shoulder",
    12: "right_shoulder",
    13: "left_elbow",
    14: "right_elbow",
    15: "left_wrist",
    16: "right_wrist",
    23: "left_hip",
    24: "right_hip",
    25: "left_knee",
    26: "right_knee",
    27: "left_ankle",
    28: "right_ankle",
    29: "left_heel",
    30: "right_heel",
    31: "left_foot_index",
    32: "right_foot_index",
}


@dataclass
class PoseEstimationResult:
    detected: bool
    landmarks_2d: np.ndarray  # (33, 3) -> x_norm, y_norm, visibility
    landmarks_world: np.ndarray  # (33, 3) -> meters (x, y, z)
    mean_visibility: float
    full_body_visible: bool
    shoulder_width_norm: float
    hip_width_norm: float
    body_height_norm: float
    torso_to_leg_ratio: float
    named_landmarks: Dict[str, Tuple[float, float, float]]


class HumanPoseEstimator:
    """Thread-safe wrapper around MediaPipe PoseLandmarker."""

    def __init__(self, model_path: Optional[Path] = None) -> None:
        settings = get_settings()
        self.model_path = model_path or (
            settings.resolve_path(settings.mediapipe_models_dir) / "pose_landmarker_lite.task"
        )
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"MediaPipe pose model not found at {self.model_path}. "
                "Download pose_landmarker_lite.task into .cache/mediapipe/."
            )

    def _create_landmarker(self) -> mp_vision.PoseLandmarker:
        base_options = mp_python.BaseOptions(model_asset_path=str(self.model_path))
        options = mp_vision.PoseLandmarkerOptions(
            base_options=base_options,
            running_mode=mp_vision.RunningMode.IMAGE,
            num_poses=1,
            min_pose_detection_confidence=0.4,
            min_pose_presence_confidence=0.4,
            min_tracking_confidence=0.4,
        )
        return mp_vision.PoseLandmarker.create_from_options(options)

    def estimate(self, image: Image.Image) -> PoseEstimationResult:
        rgb = np.ascontiguousarray(np.array(image.convert("RGB"), dtype=np.uint8))
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        with self._create_landmarker() as landmarker:
            res = landmarker.detect(mp_image)

        if not res.pose_landmarks:
            return PoseEstimationResult(
                detected=False,
                landmarks_2d=np.zeros((33, 3), dtype=np.float32),
                landmarks_world=np.zeros((33, 3), dtype=np.float32),
                mean_visibility=0.0,
                full_body_visible=False,
                shoulder_width_norm=0.0,
                hip_width_norm=0.0,
                body_height_norm=0.0,
                torso_to_leg_ratio=1.0,
                named_landmarks={},
            )

        lm2d = res.pose_landmarks[0]
        arr2d = np.array(
            [[p.x, p.y, float(getattr(p, "visibility", 1.0) or 0.0)] for p in lm2d],
            dtype=np.float32,
        )
        if res.pose_world_landmarks:
            lmw = res.pose_world_landmarks[0]
            arr_world = np.array([[p.x, p.y, p.z] for p in lmw], dtype=np.float32)
        else:
            arr_world = np.zeros((33, 3), dtype=np.float32)

        core_ids = [0, 11, 12, 23, 24, 25, 26, 27, 28]
        core_vis = arr2d[core_ids, 2]
        in_frame = np.all(
            (arr2d[[0, 11, 12, 27, 28], 0] >= -0.05)
            & (arr2d[[0, 11, 12, 27, 28], 0] <= 1.05)
            & (arr2d[[0, 11, 12, 27, 28], 1] >= -0.05)
            & (arr2d[[0, 11, 12, 27, 28], 1] <= 1.05)
        )
        full_body_visible = bool(np.min(core_vis) >= 0.35 and in_frame)

        shoulder_w = float(abs(arr2d[11, 0] - arr2d[12, 0]))
        hip_w = float(abs(arr2d[23, 0] - arr2d[24, 0]))
        top_y = float(min(arr2d[0, 1], arr2d[7, 1], arr2d[8, 1]))
        bot_y = float(max(arr2d[27, 1], arr2d[28, 1], arr2d[29, 1], arr2d[30, 1]))
        body_h = max(0.05, bot_y - top_y)

        mid_shoulder_y = 0.5 * float(arr2d[11, 1] + arr2d[12, 1])
        mid_hip_y = 0.5 * float(arr2d[23, 1] + arr2d[24, 1])
        mid_ankle_y = 0.5 * float(arr2d[27, 1] + arr2d[28, 1])
        torso_len = max(0.02, mid_hip_y - mid_shoulder_y)
        leg_len = max(0.02, mid_ankle_y - mid_hip_y)

        named = {
            name: (float(arr2d[idx, 0]), float(arr2d[idx, 1]), float(arr2d[idx, 2]))
            for idx, name in LANDMARK_NAMES.items()
        }

        return PoseEstimationResult(
            detected=True,
            landmarks_2d=arr2d,
            landmarks_world=arr_world,
            mean_visibility=float(np.mean(core_vis)),
            full_body_visible=full_body_visible,
            shoulder_width_norm=shoulder_w,
            hip_width_norm=hip_w,
            body_height_norm=body_h,
            torso_to_leg_ratio=float(torso_len / leg_len),
            named_landmarks=named,
        )
