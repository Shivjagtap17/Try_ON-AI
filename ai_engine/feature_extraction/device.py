"""Compute device selection and VRAM-aware runtime utilities."""

from __future__ import annotations

import logging
from dataclasses import dataclass

import torch

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class DeviceInfo:
    device: torch.device
    name: str
    is_cuda: bool
    vram_mb: int


def resolve_device(preferred: str = "auto") -> DeviceInfo:
    """Resolve PyTorch compute device with safe CPU fallback."""
    pref = (preferred or "auto").strip().lower()
    if pref in ("auto", "cuda", "gpu") and torch.cuda.is_available():
        idx = 0
        props = torch.cuda.get_device_properties(idx)
        vram_mb = int(props.total_memory // (1024 * 1024))
        return DeviceInfo(
            device=torch.device(f"cuda:{idx}"),
            name=props.name,
            is_cuda=True,
            vram_mb=vram_mb,
        )
    if pref == "cuda" and not torch.cuda.is_available():
        logger.warning("CUDA requested but not available; falling back to CPU.")
    return DeviceInfo(
        device=torch.device("cpu"),
        name="CPU",
        is_cuda=False,
        vram_mb=0,
    )
