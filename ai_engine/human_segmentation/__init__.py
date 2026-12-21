"""Human segmentation and multi-view capture validation package."""

from ai_engine.human_segmentation.segmenter import HumanSegmenter, SegmentationResult
from ai_engine.human_segmentation.validator import ViewValidationReport, validate_body_view

__all__ = [
    "HumanSegmenter",
    "SegmentationResult",
    "ViewValidationReport",
    "validate_body_view",
]
