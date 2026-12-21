"""Outfit matching, FAISS vector store, and personalization package."""

from ai_engine.outfit_matching.compatibility import (
    COMPLEMENTARY_SLOTS,
    OutfitCandidateScore,
    resolve_outfit_slot,
    score_colour_harmony,
    score_outfit_candidate,
)
from ai_engine.outfit_matching.personalization import (
    UserProfileSignals,
    compute_centroid,
    personalization_boost,
)
from ai_engine.outfit_matching.vector_store import FashionVectorIndex

__all__ = [
    "COMPLEMENTARY_SLOTS",
    "FashionVectorIndex",
    "OutfitCandidateScore",
    "UserProfileSignals",
    "compute_centroid",
    "personalization_boost",
    "resolve_outfit_slot",
    "score_colour_harmony",
    "score_outfit_candidate",
]
