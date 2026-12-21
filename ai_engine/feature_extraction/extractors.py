"""Modular visual & semantic feature extraction (ResNet50 baseline + OpenCLIP)."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms

from ai_engine.feature_extraction.device import DeviceInfo, resolve_device

logger = logging.getLogger(__name__)


def l2_normalize(vectors: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """L2-normalize 1D or 2D float32 arrays safely."""
    arr = np.asarray(vectors, dtype=np.float32)
    if arr.ndim == 1:
        denom = max(float(np.linalg.norm(arr)), eps)
        return (arr / denom).astype(np.float32)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms = np.maximum(norms, eps)
    return (arr / norms).astype(np.float32)


class ResNet50Extractor:
    """Upgraded PyTorch GPU/CPU ResNet50 baseline extractor (2048-D L2-normalized).

    Preserves the original ResNet50 ImageNet feature extraction concept from `main.py`/`app.py`
    while running natively on CUDA/CPU in PyTorch with batched inference.
    """

    def __init__(self, device_info: Optional[DeviceInfo] = None) -> None:
        self.device_info = device_info or resolve_device("auto")
        weights = models.ResNet50_Weights.IMAGENET1K_V2
        backbone = models.resnet50(weights=weights)
        # Drop final FC classification head -> outputs (B, 2048)
        self.model = nn.Sequential(*list(backbone.children())[:-1]).to(self.device_info.device)
        self.model.eval()
        self.transform = transforms.Compose(
            [
                transforms.Resize((224, 224), interpolation=transforms.InterpolationMode.BILINEAR),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ]
        )
        self.dim = 2048

    @torch.inference_mode()
    def extract_batch(self, images: Sequence[Image.Image]) -> np.ndarray:
        if not images:
            return np.zeros((0, self.dim), dtype=np.float32)
        tensors = torch.stack([self.transform(img.convert("RGB")) for img in images]).to(
            self.device_info.device
        )
        feats = self.model(tensors).flatten(start_dim=1).detach().cpu().numpy()
        return l2_normalize(feats)

    def extract_one(self, image: Image.Image) -> np.ndarray:
        return self.extract_batch([image])[0]


class CLIPExtractor:
    """OpenCLIP ViT-B/32 extractor for multimodal image/text semantic fashion embeddings."""

    def __init__(
        self,
        model_name: str = "ViT-B-32",
        pretrained: str = "laion2b_s34b_b79k",
        device_info: Optional[DeviceInfo] = None,
    ) -> None:
        import open_clip

        self.device_info = device_info or resolve_device("auto")
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(
            model_name, pretrained=pretrained, device=self.device_info.device
        )
        self.tokenizer = open_clip.get_tokenizer(model_name)
        self.model.eval()
        self.dim = int(self.model.visual.output_dim)

    @torch.inference_mode()
    def extract_image_batch(self, images: Sequence[Image.Image]) -> np.ndarray:
        if not images:
            return np.zeros((0, self.dim), dtype=np.float32)
        tensors = torch.stack([self.preprocess(img.convert("RGB")) for img in images]).to(
            self.device_info.device
        )
        feats = self.model.encode_image(tensors).detach().cpu().numpy()
        return l2_normalize(feats)

    def extract_one(self, image: Image.Image) -> np.ndarray:
        return self.extract_image_batch([image])[0]

    @torch.inference_mode()
    def encode_texts(self, prompts: Sequence[str]) -> np.ndarray:
        if not prompts:
            return np.zeros((0, self.dim), dtype=np.float32)
        tokens = self.tokenizer(list(prompts)).to(self.device_info.device)
        feats = self.model.encode_text(tokens).detach().cpu().numpy()
        return l2_normalize(feats)


class FashionFeaturePipeline:
    """Unified feature extraction orchestrator combining CLIP + ResNet50 baseline."""

    def __init__(
        self,
        device: str = "auto",
        enable_resnet: bool = True,
        enable_clip: bool = True,
        clip_model_name: str = "ViT-B-32",
        clip_pretrained: str = "laion2b_s34b_b79k",
    ) -> None:
        self.device_info = resolve_device(device)
        self.resnet: Optional[ResNet50Extractor] = (
            ResNet50Extractor(self.device_info) if enable_resnet else None
        )
        self.clip: Optional[CLIPExtractor] = (
            CLIPExtractor(clip_model_name, clip_pretrained, self.device_info)
            if enable_clip
            else None
        )
        if not self.resnet and not self.clip:
            raise ValueError("At least one feature extractor (ResNet50 or CLIP) must be enabled.")

    def extract_image(self, img_or_path: Image.Image | Path | str) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """Return (clip_embedding, resnet_embedding) for a single image."""
        if isinstance(img_or_path, (str, Path)):
            with Image.open(img_or_path) as im:
                rgb = im.convert("RGB")
        else:
            rgb = img_or_path.convert("RGB")

        clip_vec = self.clip.extract_one(rgb) if self.clip else None
        res_vec = self.resnet.extract_one(rgb) if self.resnet else None
        return clip_vec, res_vec

    def iter_batches(
        self, image_paths: Sequence[Path], batch_size: int = 32
    ) -> Iterable[Tuple[List[int], Optional[np.ndarray], Optional[np.ndarray]]]:
        """Stream images in memory-bounded batches with parallel disk I/O."""
        from concurrent.futures import ThreadPoolExecutor

        def _load_one(idx: int) -> Tuple[int, Optional[Image.Image]]:
            p = image_paths[idx]
            try:
                with Image.open(p) as im:
                    return idx, im.convert("RGB")
            except Exception as exc:
                logger.warning("Skipping unreadable image %s: %s", p, exc)
                return idx, None

        with ThreadPoolExecutor(max_workers=8) as pool:
            for start in range(0, len(image_paths), batch_size):
                end = min(start + batch_size, len(image_paths))
                loaded = list(pool.map(_load_one, range(start, end)))
                imgs: List[Image.Image] = []
                valid_idx: List[int] = []
                for idx, rgb in loaded:
                    if rgb is not None:
                        imgs.append(rgb)
                        valid_idx.append(idx)
                if not imgs:
                    continue
                clip_vecs = self.clip.extract_image_batch(imgs) if self.clip else None
                res_vecs = self.resnet.extract_batch(imgs) if self.resnet else None
                yield valid_idx, clip_vecs, res_vecs
