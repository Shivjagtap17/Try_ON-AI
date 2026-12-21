"""Recommendation, attribute extraction, outfit compatibility, and personalization service."""

from __future__ import annotations

import logging
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image
from sqlalchemy import select
from sqlalchemy.orm import Session

from ai_engine.feature_extraction.extractors import FashionFeaturePipeline
from ai_engine.image_classification.attributes import (
    CLIPAttributeClassifier,
    extract_dominant_colors,
)
from ai_engine.outfit_matching.compatibility import (
    COMPLEMENTARY_SLOTS,
    resolve_outfit_slot,
    score_outfit_candidate,
)
from ai_engine.outfit_matching.personalization import (
    UserProfileSignals,
    compute_centroid,
    personalization_boost,
)
from ai_engine.outfit_matching.vector_store import FashionVectorIndex
from backend.api.schemas import (
    DetectedClothingAttributes,
    MatchingOutfitResponse,
    OutfitItemOut,
    ProductOut,
    SimilarProductOut,
    SimilarSearchResponse,
)
from backend.core.config import PROJECT_ROOT, Settings, get_settings
from database.models import Product, SavedProduct, User, UserInteraction, UserPreference

logger = logging.getLogger(__name__)


def build_image_url(image_path: str) -> str:
    """Convert stored relative image path into a static URL served by FastAPI."""
    norm = image_path.replace("\\", "/")
    if norm.startswith("datasets/recommendation/"):
        rel = norm[len("datasets/recommendation/") :]
        return f"/media/dataset/{rel}"
    if norm.startswith("assets/uploads/"):
        rel = norm[len("assets/uploads/") :]
        return f"/media/uploads/{rel}"
    return f"/media/raw/{norm}"


def product_to_out(p: Product) -> ProductOut:
    return ProductOut(
        id=p.id,
        external_id=p.external_id,
        name=p.name,
        gender=p.gender,
        master_category=p.master_category,
        sub_category=p.sub_category,
        article_type=p.article_type,
        base_colour=p.base_colour,
        season=p.season,
        year=p.year,
        usage=p.usage,
        image_url=build_image_url(p.image_path),
        dominant_hex=p.dominant_hex,
        attributes=p.attributes,
    )


def product_to_dict(p: Product) -> Dict[str, Any]:
    return {
        "id": p.id,
        "gender": p.gender,
        "master_category": p.master_category,
        "sub_category": p.sub_category,
        "article_type": p.article_type,
        "base_colour": p.base_colour,
        "season": p.season,
        "usage": p.usage,
    }


class RecommendationEngine:
    """Singleton service holding loaded feature models and FAISS indices."""

    def __init__(self, settings: Optional[Settings] = None) -> None:
        self.settings = settings or get_settings()
        self._lock = threading.Lock()
        self._pipeline: Optional[FashionFeaturePipeline] = None
        self._classifier: Optional[CLIPAttributeClassifier] = None
        self.vector_index = FashionVectorIndex(self.settings.resolve_path(self.settings.indices_dir))
        self.vector_index.load()

    @property
    def pipeline(self) -> FashionFeaturePipeline:
        if self._pipeline is None:
            with self._lock:
                if self._pipeline is None:
                    self._pipeline = FashionFeaturePipeline(
                        device=self.settings.ai_device,
                        enable_resnet=self.settings.enable_resnet_baseline,
                        enable_clip=self.settings.enable_clip_model,
                        clip_model_name=self.settings.clip_model_name,
                        clip_pretrained=self.settings.clip_pretrained,
                    )
        return self._pipeline

    @property
    def classifier(self) -> Optional[CLIPAttributeClassifier]:
        if self._classifier is None and self.pipeline.clip is not None:
            with self._lock:
                if self._classifier is None and self.pipeline.clip is not None:
                    self._classifier = CLIPAttributeClassifier(self.pipeline.clip)
        return self._classifier

    def reload_index(self) -> bool:
        return self.vector_index.load()

    def build_user_signals(self, db: Session, user: Optional[User]) -> UserProfileSignals:
        if user is None:
            return UserProfileSignals()

        pref = db.scalar(select(UserPreference).where(UserPreference.user_id == user.id))
        saved_ids = set(
            db.scalars(select(SavedProduct.product_id).where(SavedProduct.user_id == user.id)).all()
        )
        interactions = db.scalars(
            select(UserInteraction).where(UserInteraction.user_id == user.id)
        ).all()

        liked_ids = {i.product_id for i in interactions if i.sentiment == "like"}
        disliked_ids = {i.product_id for i in interactions if i.sentiment == "dislike"}

        liked_vecs: List[np.ndarray] = []
        disliked_vecs: List[np.ndarray] = []
        if liked_ids or disliked_ids:
            prod_rows = db.scalars(
                select(Product).where(Product.id.in_(liked_ids | disliked_ids))
            ).all()
            for p in prod_rows:
                if p.embedding_index is None:
                    continue
                vec = self.vector_index.get_clip_vector_by_embedding_index(p.embedding_index)
                if vec is None:
                    continue
                if p.id in liked_ids:
                    liked_vecs.append(vec)
                elif p.id in disliked_ids:
                    disliked_vecs.append(vec)

        return UserProfileSignals(
            preferred_categories=set(pref.preferred_categories) if pref else set(),
            favourite_colours=set(pref.favourite_colours) if pref else set(),
            preferred_styles=set(pref.preferred_styles) if pref else set(),
            gender_preference=pref.gender_preference if pref else "All",
            liked_product_ids=liked_ids,
            disliked_product_ids=disliked_ids,
            saved_product_ids=saved_ids,
            liked_centroid=compute_centroid(liked_vecs),
            disliked_centroid=compute_centroid(disliked_vecs),
        )

    def analyze_image(self, image: Image.Image) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], DetectedClothingAttributes]:
        clip_vec, res_vec = self.pipeline.extract_image(image)
        color = extract_dominant_colors(image)
        if self.classifier is not None and clip_vec is not None:
            raw = self.classifier.classify(clip_vec, image=image)
            attrs = DetectedClothingAttributes(
                article_type=str(raw["article_type"]),
                sub_category=str(raw["sub_category"]),
                master_category=str(raw["master_category"]),
                category_confidence=float(raw["category_confidence"]),
                base_colour=str(raw.get("base_colour", color.primary_colour)),
                secondary_colour=raw.get("secondary_colour"),  # type: ignore[arg-type]
                dominant_hex=str(raw.get("dominant_hex", color.dominant_hex)),
                palette_hexes=list(raw.get("palette_hexes", color.palette_hexes)),  # type: ignore[arg-type]
                usage=str(raw["usage"]),
                usage_confidence=float(raw["usage_confidence"]),
                season=str(raw["season"]),
                pattern=str(raw["pattern"]),
                gender=str(raw["gender"]),
            )
        else:
            attrs = DetectedClothingAttributes(
                article_type="Shirts",
                sub_category="Topwear",
                master_category="Apparel",
                base_colour=color.primary_colour,
                secondary_colour=color.secondary_colour,
                dominant_hex=color.dominant_hex,
                palette_hexes=color.palette_hexes,
            )
        return clip_vec, res_vec, attrs

    def attributes_from_product(self, product: Product) -> DetectedClothingAttributes:
        attrs_extra = product.attributes
        return DetectedClothingAttributes(
            article_type=product.article_type,
            sub_category=product.sub_category,
            master_category=product.master_category,
            category_confidence=1.0,
            base_colour=product.base_colour,
            secondary_colour=attrs_extra.get("secondary_colour"),
            dominant_hex=product.dominant_hex,
            palette_hexes=attrs_extra.get("palette_hexes", [product.dominant_hex]),
            usage=product.usage,
            usage_confidence=1.0,
            season=product.season or "All",
            pattern="Catalog",
            gender=product.gender,
        )

    def find_similar(
        self,
        db: Session,
        clip_vec: Optional[np.ndarray],
        resnet_vec: Optional[np.ndarray],
        attrs: DetectedClothingAttributes,
        user: Optional[User] = None,
        top_k: int = 12,
        backend: str = "hybrid",
        gender: Optional[str] = None,
        category: Optional[str] = None,
        colour: Optional[str] = None,
        exclude_product_id: Optional[int] = None,
        query_image_url: Optional[str] = None,
    ) -> SimilarSearchResponse:
        if not self.vector_index.is_ready():
            self.vector_index.load()
        raw_hits = self.vector_index.search_similar(
            clip_query=clip_vec,
            resnet_query=resnet_vec,
            top_k=top_k,
            oversample=12,
            backend=backend,
        )
        if not raw_hits:
            return SimilarSearchResponse(
                query_attributes=attrs,
                query_image_url=query_image_url,
                backend_used=backend,
                results=[],
            )

        candidate_ids = [pid for pid, _ in raw_hits]
        products = db.scalars(select(Product).where(Product.id.in_(candidate_ids))).all()
        prod_map = {p.id: p for p in products}
        signals = self.build_user_signals(db, user)

        results: List[SimilarProductOut] = []
        for pid, sim_score in raw_hits:
            if exclude_product_id and pid == exclude_product_id:
                continue
            p = prod_map.get(pid)
            if p is None:
                continue
            if gender and gender != "All" and p.gender not in (gender, "Unisex"):
                continue
            if category and category != "All" and category not in (p.article_type, p.sub_category, p.master_category):
                continue
            if colour and colour != "All" and p.base_colour.lower() != colour.lower():
                continue

            cand_vec = (
                self.vector_index.get_clip_vector_by_embedding_index(p.embedding_index)
                if p.embedding_index is not None
                else None
            )
            boost, reasons = personalization_boost(product_to_dict(p), signals, cand_vec)
            # Soft boost if exact category matches query prediction
            cat_bonus = 0.04 if p.article_type == attrs.article_type else 0.0
            if cat_bonus > 0:
                reasons.insert(0, f"Same category ({p.article_type})")
            pers_score = round(float(sim_score) + boost + cat_bonus, 4)
            results.append(
                SimilarProductOut(
                    product=product_to_out(p),
                    similarity_score=round(float(sim_score), 4),
                    personalized_score=pers_score,
                    reasons=reasons or ["Visual & semantic embedding match"],
                )
            )

        results.sort(key=lambda r: r.personalized_score, reverse=True)
        return SimilarSearchResponse(
            query_attributes=attrs,
            query_image_url=query_image_url,
            backend_used=backend,
            results=results[:top_k],
        )

    def recommend_outfits(
        self,
        db: Session,
        attrs: DetectedClothingAttributes,
        user: Optional[User] = None,
        anchor_product: Optional[Product] = None,
        items_per_slot: int = 4,
        query_image_url: Optional[str] = None,
    ) -> MatchingOutfitResponse:
        """Recommend complementary outfit items by slot using compatibility rules + CLIP text prompts."""
        anchor_slot = resolve_outfit_slot(attrs.master_category, attrs.sub_category, attrs.article_type)
        target_slots = COMPLEMENTARY_SLOTS.get(anchor_slot, ["bottomwear", "footwear", "accessories"])
        signals = self.build_user_signals(db, user)

        anchor_dict = {
            "id": anchor_product.id if anchor_product else 0,
            "gender": attrs.gender,
            "master_category": attrs.master_category,
            "sub_category": attrs.sub_category,
            "article_type": attrs.article_type,
            "base_colour": attrs.base_colour,
            "season": attrs.season,
            "usage": attrs.usage,
        }

        outfit_slots: Dict[str, List[OutfitItemOut]] = {}
        # Encode CLIP compatibility text prompt per slot if CLIP is active
        slot_prompt_vecs: Dict[str, Optional[np.ndarray]] = {}
        if self.pipeline.clip is not None and self.vector_index.clip_index is not None:
            prompts = [
                f"{attrs.gender} {attrs.usage} {slot} outfit matching a {attrs.base_colour} {attrs.article_type}"
                for slot in target_slots
            ]
            vecs = self.pipeline.clip.encode_texts(prompts)
            for slot, v in zip(target_slots, vecs):
                slot_prompt_vecs[slot] = v

        # Fetch candidate pool efficiently from DB (filtered by compatible gender if known)
        stmt = select(Product)
        if attrs.gender in ("Men", "Women"):
            stmt = stmt.where(Product.gender.in_([attrs.gender, "Unisex"]))
        pool = db.scalars(stmt.limit(4000)).all()

        # Group pool by slot
        by_slot: Dict[str, List[Product]] = {s: [] for s in target_slots}
        for p in pool:
            if anchor_product and p.id == anchor_product.id:
                continue
            s = resolve_outfit_slot(p.master_category, p.sub_category, p.article_type)
            if s in by_slot:
                by_slot[s].append(p)

        for slot in target_slots:
            candidates = by_slot.get(slot, [])
            prompt_vec = slot_prompt_vecs.get(slot)
            scored: List[OutfitItemOut] = []
            for p in candidates:
                cand_vec = (
                    self.vector_index.get_clip_vector_by_embedding_index(p.embedding_index)
                    if p.embedding_index is not None
                    else None
                )
                clip_sim = float(np.dot(cand_vec, prompt_vec)) if (cand_vec is not None and prompt_vec is not None) else None
                comp = score_outfit_candidate(anchor_dict, product_to_dict(p), clip_prompt_similarity=clip_sim)
                boost, pref_reasons = personalization_boost(product_to_dict(p), signals, cand_vec)
                final_score = round(comp.score + boost, 4)
                scored.append(
                    OutfitItemOut(
                        product=product_to_out(p),
                        slot=slot,
                        compatibility_score=comp.score,
                        personalized_score=final_score,
                        reasons=comp.reasons + pref_reasons,
                    )
                )
            scored.sort(key=lambda x: x.personalized_score, reverse=True)
            outfit_slots[slot] = scored[:items_per_slot]

        summary = (
            f"Styled around your {attrs.base_colour} {attrs.article_type} ({attrs.usage}) "
            f"with colour-harmonized complementary pieces across {', '.join(target_slots)}."
        )
        return MatchingOutfitResponse(
            anchor_attributes=attrs,
            anchor_product=product_to_out(anchor_product) if anchor_product else None,
            query_image_url=query_image_url,
            outfit_slots=outfit_slots,
            styling_summary=summary,
        )

    def recommend_personalized(
        self,
        db: Session,
        user: Optional[User],
        limit: int = 16,
    ) -> List[SimilarProductOut]:
        """Return personalized recommendations based on preferences, likes, and dislikes."""
        signals = self.build_user_signals(db, user)
        products = db.scalars(select(Product).limit(1500)).all()
        scored: List[SimilarProductOut] = []
        for p in products:
            if p.id in signals.disliked_product_ids:
                continue
            cand_vec = (
                self.vector_index.get_clip_vector_by_embedding_index(p.embedding_index)
                if p.embedding_index is not None
                else None
            )
            boost, reasons = personalization_boost(product_to_dict(p), signals, cand_vec)
            base_score = 0.50
            if p.id in signals.saved_product_ids:
                base_score += 0.05
            total = round(base_score + boost, 4)
            scored.append(
                SimilarProductOut(
                    product=product_to_out(p),
                    similarity_score=base_score,
                    personalized_score=total,
                    reasons=reasons or ["Popular in TRY ON catalog"],
                )
            )
        scored.sort(key=lambda r: r.personalized_score, reverse=True)
        return scored[:limit]


_engine_instance: Optional[RecommendationEngine] = None


def get_recommendation_engine() -> RecommendationEngine:
    global _engine_instance
    if _engine_instance is None:
        _engine_instance = RecommendationEngine()
    return _engine_instance
