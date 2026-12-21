"""Feature extraction package."""

from ai_engine.feature_extraction.device import DeviceInfo, resolve_device
from ai_engine.feature_extraction.extractors import (
    CLIPExtractor,
    FashionFeaturePipeline,
    ResNet50Extractor,
    l2_normalize,
)

__all__ = [
    "CLIPExtractor",
    "DeviceInfo",
    "FashionFeaturePipeline",
    "ResNet50Extractor",
    "l2_normalize",
    "resolve_device",
]
