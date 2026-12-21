"""Clothing colour extraction (HSV/CIELAB) and CLIP zero-shot attribute classification."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image

from ai_engine.feature_extraction.extractors import CLIPExtractor

# Canonical fashion palette in RGB -> name
FASHION_COLOR_PALETTE: Dict[str, Tuple[int, int, int]] = {
    "Black": (22, 22, 25),
    "Charcoal": (58, 60, 66),
    "Grey": (135, 138, 145),
    "White": (242, 242, 240),
    "Cream": (235, 226, 205),
    "Beige": (212, 194, 163),
    "Tan": (186, 150, 112),
    "Brown": (110, 72, 46),
    "Navy Blue": (27, 42, 74),
    "Blue": (48, 102, 178),
    "Light Blue": (135, 178, 220),
    "Teal": (32, 128, 128),
    "Green": (46, 125, 72),
    "Olive": (98, 108, 56),
    "Yellow": (225, 190, 52),
    "Orange": (222, 118, 42),
    "Red": (188, 42, 42),
    "Maroon": (112, 32, 44),
    "Pink": (224, 135, 162),
    "Purple": (118, 68, 148),
}

CATEGORY_LABELS: List[Tuple[str, str, str]] = [
    # (article_type, sub_category, master_category)
    ("Shirts", "Topwear", "Apparel"),
    ("Tshirts", "Topwear", "Apparel"),
    ("Tops", "Topwear", "Apparel"),
    ("Sweaters", "Topwear", "Apparel"),
    ("Sweatshirts", "Topwear", "Apparel"),
    ("Jackets", "Topwear", "Apparel"),
    ("Blazers", "Topwear", "Apparel"),
    ("Coats", "Topwear", "Apparel"),
    ("Kurtas", "Topwear", "Apparel"),
    ("Jeans", "Bottomwear", "Apparel"),
    ("Trousers", "Bottomwear", "Apparel"),
    ("Shorts", "Bottomwear", "Apparel"),
    ("Skirts", "Bottomwear", "Apparel"),
    ("Track Pants", "Bottomwear", "Apparel"),
    ("Dresses", "Dress", "Apparel"),
    ("Casual Shoes", "Shoes", "Footwear"),
    ("Sports Shoes", "Shoes", "Footwear"),
    ("Formal Shoes", "Shoes", "Footwear"),
    ("Heels", "Shoes", "Footwear"),
    ("Sandals", "Flip Flops", "Footwear"),
    ("Watches", "Watches", "Accessories"),
    ("Handbags", "Bags", "Accessories"),
    ("Backpacks", "Bags", "Accessories"),
    ("Belts", "Belts", "Accessories"),
    ("Sunglasses", "Eyewear", "Accessories"),
]

USAGE_LABELS = ["Casual", "Formal", "Sports", "Ethnic", "Party", "Smart Casual"]
SEASON_LABELS = ["Summer", "Winter", "Fall", "Spring"]
PATTERN_LABELS = ["Solid", "Striped", "Checked", "Printed", "Floral", "Textured"]
GENDER_LABELS = ["Men", "Women", "Unisex"]


def _rgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    arr = np.uint8(np.clip(rgb, 0, 255)).reshape(-1, 1, 3)
    lab = cv2.cvtColor(arr, cv2.COLOR_RGB2LAB).reshape(-1, 3).astype(np.float32)
    return lab


_PALETTE_NAMES = list(FASHION_COLOR_PALETTE.keys())
_PALETTE_LAB = _rgb_to_lab(np.array([FASHION_COLOR_PALETTE[k] for k in _PALETTE_NAMES]))


@dataclass
class ColorInfo:
    primary_colour: str
    secondary_colour: Optional[str]
    dominant_hex: str
    palette_hexes: List[str]
    is_neutral: bool


NEUTRAL_COLOURS = {"Black", "Charcoal", "Grey", "White", "Cream", "Beige", "Tan", "Brown", "Navy Blue"}


def extract_dominant_colors(image: Image.Image) -> ColorInfo:
    """Extract garment colors while suppressing uniform studio backgrounds."""
    rgb = np.array(image.convert("RGB").resize((64, 64), Image.Resampling.BILINEAR))
    h, w, _ = rgb.shape

    # Sample border pixels to detect light/uniform studio background
    border = np.concatenate(
        [rgb[0, :], rgb[-1, :], rgb[:, 0], rgb[:, -1]], axis=0
    ).astype(np.float32)
    bg_median = np.median(border, axis=0)

    # Center-biased crop (garments usually occupy center 70%)
    cy0, cy1 = int(h * 0.12), int(h * 0.88)
    cx0, cx1 = int(w * 0.12), int(w * 0.88)
    center = rgb[cy0:cy1, cx0:cx1].reshape(-1, 3).astype(np.float32)

    # Filter out pixels very close to border background colour (unless image itself is white shirt on white)
    dist_bg = np.linalg.norm(center - bg_median[None, :], axis=1)
    fg_pixels = center[dist_bg > 22.0]
    if len(fg_pixels) < 80:
        fg_pixels = center

    # KMeans (k=3) via OpenCV for deterministic dominant clusters
    k = min(3, len(fg_pixels))
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0)
    _, labels, centers = cv2.kmeans(
        fg_pixels.astype(np.float32), k, None, criteria, 3, cv2.KMEANS_PP_CENTERS
    )
    counts = np.bincount(labels.flatten(), minlength=k)
    order = np.argsort(-counts)
    ordered_centers = centers[order]

    hexes = [f"#{int(c[0]):02x}{int(c[1]):02x}{int(c[2]):02x}" for c in ordered_centers]
    centers_lab = _rgb_to_lab(ordered_centers)

    mapped_names: List[str] = []
    for lab_vec in centers_lab:
        dists = np.linalg.norm(_PALETTE_LAB - lab_vec[None, :], axis=1)
        mapped_names.append(_PALETTE_NAMES[int(np.argmin(dists))])

    primary = mapped_names[0]
    secondary = mapped_names[1] if len(mapped_names) > 1 and mapped_names[1] != primary else None
    return ColorInfo(
        primary_colour=primary,
        secondary_colour=secondary,
        dominant_hex=hexes[0],
        palette_hexes=hexes,
        is_neutral=primary in NEUTRAL_COLOURS,
    )


class CLIPAttributeClassifier:
    """Zero-shot CLIP classifier for clothing category, usage, season, pattern, and gender."""

    def __init__(self, clip_extractor: CLIPExtractor) -> None:
        self.clip = clip_extractor
        self._category_prompts = [
            f"a studio fashion product photo of {art.lower()}" for art, _, _ in CATEGORY_LABELS
        ]
        self._usage_prompts = [f"{u.lower()} fashion apparel item" for u in USAGE_LABELS]
        self._season_prompts = [f"{s.lower()} season clothing" for s in SEASON_LABELS]
        self._pattern_prompts = [f"{p.lower()} fabric clothing" for p in PATTERN_LABELS]
        self._gender_prompts = [f"{g.lower()} fashion clothing" for g in GENDER_LABELS]

        self._cat_emb = self.clip.encode_texts(self._category_prompts)
        self._use_emb = self.clip.encode_texts(self._usage_prompts)
        self._sea_emb = self.clip.encode_texts(self._season_prompts)
        self._pat_emb = self.clip.encode_texts(self._pattern_prompts)
        self._gen_emb = self.clip.encode_texts(self._gender_prompts)

    @staticmethod
    def _softmax_top(image_emb: np.ndarray, text_embs: np.ndarray, temp: float = 25.0) -> Tuple[int, float]:
        logits = (text_embs @ image_emb.reshape(-1)) * temp
        logits = logits - np.max(logits)
        probs = np.exp(logits) / np.sum(np.exp(logits))
        idx = int(np.argmax(probs))
        return idx, float(probs[idx])

    def classify(self, image_embedding: np.ndarray, image: Optional[Image.Image] = None) -> Dict[str, object]:
        cat_idx, cat_conf = self._softmax_top(image_embedding, self._cat_emb)
        use_idx, use_conf = self._softmax_top(image_embedding, self._use_emb)
        sea_idx, _ = self._softmax_top(image_embedding, self._sea_emb)
        pat_idx, _ = self._softmax_top(image_embedding, self._pat_emb)
        gen_idx, _ = self._softmax_top(image_embedding, self._gen_emb)

        article_type, sub_category, master_category = CATEGORY_LABELS[cat_idx]
        result: Dict[str, object] = {
            "article_type": article_type,
            "sub_category": sub_category,
            "master_category": master_category,
            "category_confidence": round(cat_conf, 4),
            "usage": USAGE_LABELS[use_idx],
            "usage_confidence": round(use_conf, 4),
            "season": SEASON_LABELS[sea_idx],
            "pattern": PATTERN_LABELS[pat_idx],
            "gender": GENDER_LABELS[gen_idx],
        }
        if image is not None:
            color = extract_dominant_colors(image)
            result["base_colour"] = color.primary_colour
            result["secondary_colour"] = color.secondary_colour
            result["dominant_hex"] = color.dominant_hex
            result["palette_hexes"] = color.palette_hexes
        return result
