"""Multi-view (front, side, back) full-body image quality and pose suitability validator."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Literal, Tuple

import cv2
import numpy as np
from PIL import Image

from ai_engine.human_segmentation.segmenter import HumanSegmenter, SegmentationResult
from ai_engine.pose_estimation.pose import HumanPoseEstimator, PoseEstimationResult

ViewName = Literal["front", "side", "back"]


@dataclass
class ViewValidationReport:
    view: ViewName
    passed: bool
    score: float
    resolution: Tuple[int, int]
    brightness: float
    sharpness: float
    foreground_ratio: float
    full_body_visible: bool
    issues: List[str] = field(default_factory=list)
    guidance: List[str] = field(default_factory=list)
    pose: PoseEstimationResult | None = None
    segmentation: SegmentationResult | None = None


def validate_body_view(
    image: Image.Image,
    view: ViewName,
    pose_estimator: HumanPoseEstimator,
    segmenter: HumanSegmenter,
) -> ViewValidationReport:
    """Evaluate resolution, lighting, blur, segmentation, framing, and view angle suitability."""
    rgb = image.convert("RGB")
    w, h = rgb.size
    gray = cv2.cvtColor(np.array(rgb), cv2.COLOR_RGB2GRAY)

    brightness = float(np.mean(gray))
    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())

    issues: List[str] = []
    guidance: List[str] = []

    # 1. Resolution check
    if h < 384 or w < 240:
        issues.append(f"Resolution too low ({w}x{h}px). Minimum 240x384px required (720p+ recommended).")
        guidance.append("Upload a full-body photo captured with a standard smartphone camera without thumbnail compression.")

    # 2. Lighting check
    if brightness < 40.0:
        issues.append(f"Image is too dark (luminance {brightness:.0f}/255).")
        guidance.append("Move to even front-facing indoor or daylight lighting.")
    elif brightness > 235.0:
        issues.append(f"Image is overexposed (luminance {brightness:.0f}/255).")
        guidance.append("Avoid harsh direct backlighting or blown-out exposure.")

    # 3. Sharpness / blur check
    if sharpness < 25.0:
        issues.append(f"Image appears blurry (sharpness {sharpness:.1f}).")
        guidance.append("Keep the camera steady or use a timer so body contours remain crisp.")

    # 4. Human segmentation & background separation
    seg = segmenter.segment(rgb)
    if seg.foreground_ratio < 0.05:
        issues.append("No clear human figure detected in frame.")
        guidance.append("Stand 2–3 meters back against a plain contrasting wall.")
    elif seg.foreground_ratio > 0.85:
        issues.append("Subject fills too much of the frame; edges may be clipped.")
        guidance.append("Step back so full head-to-toe silhouette fits with margin.")

    # 5. Pose & full-body landmark check
    pose = pose_estimator.estimate(rgb)
    if not pose.detected:
        issues.append("Could not detect human body landmarks.")
        guidance.append("Ensure your full body is visible, wearing fitted clothing against a clear background.")
    elif not pose.full_body_visible:
        issues.append("Full body (head through ankles) is not clearly visible.")
        guidance.append("Include your entire head and both feet/ankles inside the photograph.")

    # 6. Camera angle / view suitability check
    if pose.detected and pose.body_height_norm > 0.1:
        shoulder_aspect = pose.shoulder_width_norm / pose.body_height_norm
        if view in ("front", "back") and shoulder_aspect < 0.12:
            issues.append(f"For '{view}' view, subject appears sideways rather than facing camera/away.")
            guidance.append(f"Face directly {'toward' if view == 'front' else 'away from'} the camera in a neutral A-pose.")
        elif view == "side" and shoulder_aspect > 0.24:
            issues.append("For 'side' view, subject appears front-facing instead of a 90-degree profile.")
            guidance.append("Turn 90 degrees sideways so shoulder depth and torso profile are visible.")

    # Compute quality score [0, 1]
    score = 1.0
    if h < 384 or w < 240:
        score -= 0.35
    if brightness < 40 or brightness > 235:
        score -= 0.20
    if sharpness < 25:
        score -= 0.20
    if not pose.detected:
        score -= 0.45
    elif not pose.full_body_visible:
        score -= 0.25
    if seg.foreground_ratio < 0.05 or seg.foreground_ratio > 0.85:
        score -= 0.25
    score = max(0.0, round(score, 3))

    passed = len(issues) == 0
    return ViewValidationReport(
        view=view,
        passed=passed,
        score=score,
        resolution=(w, h),
        brightness=round(brightness, 1),
        sharpness=round(sharpness, 1),
        foreground_ratio=round(seg.foreground_ratio, 4),
        full_body_visible=pose.full_body_visible,
        issues=issues,
        guidance=guidance,
        pose=pose,
        segmentation=seg,
    )
