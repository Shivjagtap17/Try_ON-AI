"""Unit tests for outfit compatibility and personalization logic."""

from __future__ import annotations

import numpy as np

from ai_engine.outfit_matching.compatibility import (
    resolve_outfit_slot,
    score_colour_harmony,
    score_outfit_candidate,
)
from ai_engine.outfit_matching.personalization import (
    UserProfileSignals,
    compute_centroid,
    personalization_boost,
)


def test_resolve_outfit_slot_mapping() -> None:
    assert resolve_outfit_slot("Apparel", "Topwear", "Shirts") == "topwear"
    assert resolve_outfit_slot("Apparel", "Topwear", "Jackets") == "outerwear"
    assert resolve_outfit_slot("Apparel", "Bottomwear", "Trousers") == "bottomwear"
    assert resolve_outfit_slot("Footwear", "Shoes", "Casual Shoes") == "footwear"
    assert resolve_outfit_slot("Accessories", "Watches", "Watches") == "accessories"


def test_navy_shirt_pairs_better_with_beige_than_red() -> None:
    navy_beige, _ = score_colour_harmony("Navy Blue", "Beige")
    navy_red, _ = score_colour_harmony("Navy Blue", "Red")
    assert navy_beige > navy_red
    assert navy_beige >= 0.95


def test_outfit_compatibility_prefers_casual_beige_trousers_over_formal_mismatch() -> None:
    anchor = {
        "id": 1,
        "gender": "Men",
        "master_category": "Apparel",
        "sub_category": "Topwear",
        "article_type": "Shirts",
        "base_colour": "Navy Blue",
        "season": "Summer",
        "usage": "Casual",
    }
    beige_trousers = {
        "id": 2,
        "gender": "Men",
        "master_category": "Apparel",
        "sub_category": "Bottomwear",
        "article_type": "Trousers",
        "base_colour": "Beige",
        "season": "Summer",
        "usage": "Casual",
    }
    neon_formal = {
        "id": 3,
        "gender": "Women",
        "master_category": "Apparel",
        "sub_category": "Bottomwear",
        "article_type": "Skirts",
        "base_colour": "Orange",
        "season": "Winter",
        "usage": "Formal",
    }

    s_good = score_outfit_candidate(anchor, beige_trousers)
    s_bad = score_outfit_candidate(anchor, neon_formal)
    assert s_good.slot == "bottomwear"
    assert s_good.score > s_bad.score


def test_personalization_boost_and_dislike_suppression() -> None:
    signals = UserProfileSignals(
        preferred_categories={"Trousers"},
        favourite_colours={"Beige"},
        preferred_styles={"Casual"},
        gender_preference="Men",
        disliked_product_ids={99},
        liked_centroid=compute_centroid([np.array([1.0, 0.0, 0.0], dtype=np.float32)]),
    )
    good_prod = {
        "id": 10,
        "article_type": "Trousers",
        "sub_category": "Bottomwear",
        "base_colour": "Beige",
        "usage": "Casual",
        "gender": "Men",
    }
    disliked_prod = {
        "id": 99,
        "article_type": "Trousers",
        "sub_category": "Bottomwear",
        "base_colour": "Beige",
        "usage": "Casual",
        "gender": "Men",
    }
    boost, reasons = personalization_boost(
        good_prod, signals, candidate_clip_vec=np.array([1.0, 0.0, 0.0], dtype=np.float32)
    )
    assert boost > 0.25
    assert len(reasons) >= 3

    d_boost, _ = personalization_boost(disliked_prod, signals)
    assert d_boost < 0
