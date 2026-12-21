"""User preference personalization and interaction-aware re-ranking."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Set, Tuple

import numpy as np


@dataclass
class UserProfileSignals:
    preferred_categories: Set[str] = field(default_factory=set)
    favourite_colours: Set[str] = field(default_factory=set)
    preferred_styles: Set[str] = field(default_factory=set)
    gender_preference: str = "All"
    liked_product_ids: Set[int] = field(default_factory=set)
    disliked_product_ids: Set[int] = field(default_factory=set)
    saved_product_ids: Set[int] = field(default_factory=set)
    liked_centroid: Optional[np.ndarray] = None
    disliked_centroid: Optional[np.ndarray] = None


def compute_centroid(vectors: Iterable[np.ndarray]) -> Optional[np.ndarray]:
    vecs = [np.asarray(v, dtype=np.float32) for v in vectors if v is not None]
    if not vecs:
        return None
    mean = np.mean(np.stack(vecs, axis=0), axis=0)
    norm = float(np.linalg.norm(mean))
    if norm < 1e-12:
        return None
    return (mean / norm).astype(np.float32)


def personalization_boost(
    product: Dict[str, object],
    signals: UserProfileSignals,
    candidate_clip_vec: Optional[np.ndarray] = None,
) -> Tuple[float, List[str]]:
    """Compute additive personalization boost in [-0.50, +0.35] and explanations."""
    pid = int(product["id"])
    if pid in signals.disliked_product_ids:
        return -0.50, ["Hidden/downranked due to prior dislike"]

    boost = 0.0
    reasons: List[str] = []

    art = str(product.get("article_type", ""))
    sub = str(product.get("sub_category", ""))
    col = str(product.get("base_colour", ""))
    use = str(product.get("usage", ""))
    gen = str(product.get("gender", ""))

    if art in signals.preferred_categories or sub in signals.preferred_categories:
        boost += 0.10
        reasons.append(f"Matches preferred category ({art or sub})")

    if col in signals.favourite_colours:
        boost += 0.10
        reasons.append(f"Matches favourite colour ({col})")

    if use in signals.preferred_styles:
        boost += 0.08
        reasons.append(f"Matches preferred style ({use})")

    if signals.gender_preference not in ("", "All") and gen not in (signals.gender_preference, "Unisex"):
        boost -= 0.15

    if candidate_clip_vec is not None:
        if signals.liked_centroid is not None:
            like_sim = float(np.dot(candidate_clip_vec, signals.liked_centroid))
            if like_sim > 0.25:
                boost += min(0.10, (like_sim - 0.25) * 0.25)
                reasons.append("Aligned with your liked items")
        if signals.disliked_centroid is not None:
            dislike_sim = float(np.dot(candidate_clip_vec, signals.disliked_centroid))
            if dislike_sim > 0.65:
                boost -= 0.12

    return round(boost, 4), reasons
