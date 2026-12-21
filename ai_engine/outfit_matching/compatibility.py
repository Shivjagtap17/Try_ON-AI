"""Outfit compatibility engine combining garment slot graphs, colour harmony, and style rules.

Explicitly distinct from visual similarity: a navy-blue shirt recommends beige/black trousers,
white sneakers, jackets, and complementary accessories rather than other navy shirts.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple


# Normalize article types & sub-categories into outfit slots
OUTERWEAR_TYPES = {"Jackets", "Blazers", "Coats", "Sweaters", "Sweatshirts", "Shrug", "Waistcoat"}
TOPWEAR_TYPES = {"Shirts", "Tshirts", "Tops", "Kurtas", "Kurtis", "Tunics", "Camisoles"}
BOTTOMWEAR_TYPES = {"Jeans", "Trousers", "Shorts", "Skirts", "Track Pants", "Capris", "Leggings", "Salwar"}
DRESS_TYPES = {"Dresses", "Jumpsuit", "Sarees", "Kurta Sets"}
FOOTWEAR_SUBCATEGORIES = {"Shoes", "Flip Flops", "Sandal"}
ACCESSORY_SUBCATEGORIES = {"Watches", "Bags", "Belts", "Eyewear", "Jewellery", "Wallets", "Ties", "Headwear"}


def resolve_outfit_slot(master_category: str, sub_category: str, article_type: str) -> str:
    """Map catalog metadata to a canonical outfit slot."""
    art = (article_type or "").strip()
    sub = (sub_category or "").strip()
    master = (master_category or "").strip()

    if art in OUTERWEAR_TYPES:
        return "outerwear"
    if art in DRESS_TYPES or sub == "Dress":
        return "dress"
    if art in BOTTOMWEAR_TYPES or sub == "Bottomwear":
        return "bottomwear"
    if art in TOPWEAR_TYPES or sub == "Topwear":
        return "topwear"
    if master == "Footwear" or sub in FOOTWEAR_SUBCATEGORIES or "Shoe" in art or art in {"Heels", "Flats", "Sandals", "Flip Flops", "Sneakers"}:
        return "footwear"
    if master == "Accessories" or sub in ACCESSORY_SUBCATEGORIES:
        return "accessories"
    return "accessories"


COMPLEMENTARY_SLOTS: Dict[str, List[str]] = {
    "topwear": ["bottomwear", "footwear", "outerwear", "accessories"],
    "bottomwear": ["topwear", "footwear", "outerwear", "accessories"],
    "outerwear": ["topwear", "bottomwear", "footwear", "accessories"],
    "footwear": ["bottomwear", "topwear", "outerwear", "accessories"],
    "dress": ["footwear", "outerwear", "accessories"],
    "accessories": ["topwear", "bottomwear", "footwear", "outerwear"],
}


# Perceptual fashion colour compatibility matrix (symmetric curated pairings + neutral versatility)
NEUTRALS = {"Black", "White", "Cream", "Beige", "Grey", "Charcoal", "Tan", "Navy Blue", "Silver"}

CURATED_COLOR_HARMONY: Dict[str, Dict[str, float]] = {
    "Navy Blue": {"Beige": 0.98, "White": 0.96, "Cream": 0.95, "Grey": 0.92, "Black": 0.88, "Tan": 0.92, "Brown": 0.86, "Olive": 0.82, "Maroon": 0.80, "Light Blue": 0.84},
    "Blue": {"White": 0.95, "Beige": 0.92, "Black": 0.90, "Grey": 0.88, "Tan": 0.88, "Brown": 0.84, "Cream": 0.90, "Navy Blue": 0.80},
    "Light Blue": {"White": 0.95, "Beige": 0.93, "Navy Blue": 0.92, "Grey": 0.88, "Black": 0.85, "Tan": 0.89},
    "Black": {"White": 0.96, "Grey": 0.93, "Beige": 0.90, "Red": 0.86, "Blue": 0.88, "Navy Blue": 0.86, "Olive": 0.86, "Cream": 0.92, "Tan": 0.86, "Charcoal": 0.85},
    "White": {"Navy Blue": 0.96, "Black": 0.96, "Blue": 0.94, "Beige": 0.93, "Olive": 0.90, "Grey": 0.90, "Brown": 0.88, "Maroon": 0.88, "Green": 0.86, "Pink": 0.86},
    "Beige": {"Navy Blue": 0.98, "White": 0.94, "Black": 0.92, "Brown": 0.90, "Olive": 0.90, "Maroon": 0.86, "Blue": 0.91, "Light Blue": 0.92},
    "Grey": {"Black": 0.94, "White": 0.93, "Navy Blue": 0.92, "Blue": 0.88, "Pink": 0.86, "Maroon": 0.85, "Olive": 0.84},
    "Olive": {"White": 0.92, "Black": 0.90, "Beige": 0.91, "Cream": 0.90, "Tan": 0.88, "Navy Blue": 0.84, "Brown": 0.85},
    "Brown": {"Beige": 0.92, "Cream": 0.93, "White": 0.90, "Blue": 0.88, "Navy Blue": 0.88, "Olive": 0.86, "Tan": 0.86},
    "Maroon": {"Beige": 0.92, "Black": 0.90, "White": 0.90, "Grey": 0.88, "Navy Blue": 0.85, "Cream": 0.90},
    "Red": {"Black": 0.92, "White": 0.92, "Navy Blue": 0.88, "Blue": 0.86, "Beige": 0.85, "Grey": 0.84},
    "Green": {"White": 0.90, "Beige": 0.90, "Black": 0.88, "Brown": 0.85, "Cream": 0.88, "Tan": 0.86},
    "Pink": {"White": 0.92, "Grey": 0.90, "Navy Blue": 0.88, "Beige": 0.88, "Black": 0.86, "Blue": 0.85},
    "Yellow": {"Navy Blue": 0.90, "Blue": 0.88, "White": 0.90, "Black": 0.85, "Grey": 0.84, "Beige": 0.84},
    "Purple": {"White": 0.88, "Black": 0.88, "Grey": 0.88, "Beige": 0.84, "Cream": 0.86},
    "Orange": {"Navy Blue": 0.88, "White": 0.88, "Beige": 0.86, "Black": 0.84, "Brown": 0.84},
    "Teal": {"White": 0.90, "Beige": 0.89, "Black": 0.86, "Grey": 0.86, "Cream": 0.88},
}


def score_colour_harmony(anchor_colour: str, candidate_colour: str, same_garment_pair: bool = False) -> Tuple[float, str]:
    """Compute perceptual fashion colour compatibility between anchor and candidate."""
    a = (anchor_colour or "Unknown").strip()
    c = (candidate_colour or "Unknown").strip()

    if a == "Unknown" or c == "Unknown":
        return 0.65, "Versatile neutral tone pairing"

    if a in CURATED_COLOR_HARMONY and c in CURATED_COLOR_HARMONY[a]:
        score = CURATED_COLOR_HARMONY[a][c]
        return score, f"Curated colour harmony ({a} + {c})"

    if c in CURATED_COLOR_HARMONY and a in CURATED_COLOR_HARMONY[c]:
        score = CURATED_COLOR_HARMONY[c][a]
        return score, f"Curated colour harmony ({a} + {c})"

    if a == c:
        if a in {"Black", "Navy Blue", "Grey", "White"}:
            return (0.78 if same_garment_pair else 0.84), f"Tonal monochrome ({a})"
        return 0.45, f"Avoids over-matching identical {a} tone"

    if a in NEUTRALS or c in NEUTRALS:
        return 0.82, f"Balanced neutral contrast ({a} + {c})"

    return 0.55, f"Statement contrast ({a} + {c})"


USAGE_COMPATIBILITY: Dict[str, Dict[str, float]] = {
    "Casual": {"Casual": 1.0, "Smart Casual": 0.88, "Sports": 0.72, "Travel": 0.85, "Formal": 0.35, "Ethnic": 0.30, "Party": 0.60},
    "Smart Casual": {"Smart Casual": 1.0, "Casual": 0.90, "Formal": 0.82, "Party": 0.78, "Sports": 0.40, "Ethnic": 0.35},
    "Formal": {"Formal": 1.0, "Smart Casual": 0.82, "Party": 0.72, "Casual": 0.38, "Sports": 0.10, "Ethnic": 0.35},
    "Sports": {"Sports": 1.0, "Casual": 0.76, "Travel": 0.72, "Smart Casual": 0.35, "Formal": 0.08, "Ethnic": 0.08},
    "Ethnic": {"Ethnic": 1.0, "Party": 0.75, "Formal": 0.45, "Casual": 0.38, "Sports": 0.08},
    "Party": {"Party": 1.0, "Smart Casual": 0.82, "Formal": 0.76, "Casual": 0.65, "Ethnic": 0.72, "Sports": 0.15},
}


def score_usage_compatibility(anchor_usage: str, candidate_usage: str) -> Tuple[float, str]:
    au = (anchor_usage or "Casual").strip()
    cu = (candidate_usage or "Casual").strip()
    table = USAGE_COMPATIBILITY.get(au)
    if table and cu in table:
        s = table[cu]
        return s, f"Occasion match ({au} + {cu})"
    if au == cu:
        return 0.95, f"Matched {au} occasion"
    return 0.65, f"Cross-occasion pairing ({au} + {cu})"


def score_gender_compatibility(anchor_gender: str, candidate_gender: str) -> float:
    ag = (anchor_gender or "Unisex").strip()
    cg = (candidate_gender or "Unisex").strip()
    if ag == cg or ag == "Unisex" or cg == "Unisex":
        return 1.0
    if {ag, cg} in ({"Men", "Boys"}, {"Women", "Girls"}):
        return 0.75
    return 0.15


def score_season_compatibility(anchor_season: str, candidate_season: str) -> float:
    as_ = (anchor_season or "All").strip()
    cs = (candidate_season or "All").strip()
    if as_ in ("All", "") or cs in ("All", "") or as_ == cs:
        return 1.0
    warm = {"Summer", "Spring"}
    cool = {"Winter", "Fall"}
    if (as_ in warm and cs in warm) or (as_ in cool and cs in cool):
        return 0.85
    return 0.50


@dataclass
class OutfitCandidateScore:
    product_id: int
    slot: str
    score: float
    reasons: List[str]


def score_outfit_candidate(
    anchor: Dict[str, str],
    candidate: Dict[str, str],
    clip_prompt_similarity: Optional[float] = None,
) -> OutfitCandidateScore:
    """Evaluate how well a candidate item complements an anchor item in a complete outfit."""
    anchor_slot = resolve_outfit_slot(
        anchor.get("master_category", ""),
        anchor.get("sub_category", ""),
        anchor.get("article_type", ""),
    )
    cand_slot = resolve_outfit_slot(
        candidate.get("master_category", ""),
        candidate.get("sub_category", ""),
        candidate.get("article_type", ""),
    )

    color_score, color_reason = score_colour_harmony(
        anchor.get("base_colour", "Unknown"),
        candidate.get("base_colour", "Unknown"),
        same_garment_pair=(anchor_slot == cand_slot),
    )
    usage_score, usage_reason = score_usage_compatibility(
        anchor.get("usage", "Casual"),
        candidate.get("usage", "Casual"),
    )
    gender_score = score_gender_compatibility(
        anchor.get("gender", "Unisex"),
        candidate.get("gender", "Unisex"),
    )
    season_score = score_season_compatibility(
        anchor.get("season", "All"),
        candidate.get("season", "All"),
    )

    # Weighted compatibility (colour + style/occasion + gender + season + optional CLIP text match)
    base_score = 0.42 * color_score + 0.30 * usage_score + 0.18 * gender_score + 0.10 * season_score
    if clip_prompt_similarity is not None:
        # Normalize cosine sim roughly from [0.15, 0.40] -> [0, 1]
        clip_norm = max(0.0, min(1.0, (clip_prompt_similarity - 0.15) / 0.25))
        total = 0.80 * base_score + 0.20 * clip_norm
    else:
        total = base_score

    reasons = [color_reason, usage_reason]
    if gender_score >= 0.99:
        reasons.append(f"Aligned fit ({candidate.get('gender', 'Unisex')})")
    if season_score >= 0.85 and candidate.get("season"):
        reasons.append(f"Season fit ({candidate.get('season')})")

    return OutfitCandidateScore(
        product_id=int(candidate["id"]),
        slot=cand_slot,
        score=round(float(total), 4),
        reasons=reasons,
    )
