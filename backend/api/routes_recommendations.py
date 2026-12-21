"""Fashion recommendation API routes: similar items, matching outfits, personalized feed."""

from __future__ import annotations

from typing import List, Optional

from fastapi import APIRouter, Depends, File, HTTPException, Query, UploadFile, status
from PIL import Image
from sqlalchemy.orm import Session

from backend.api.schemas import (
    MatchingOutfitResponse,
    SimilarProductOut,
    SimilarSearchResponse,
)
from backend.authentication.security import get_optional_user
from backend.core.config import PROJECT_ROOT, get_settings
from backend.image_processing.validator import validate_and_save_clothing_image
from backend.recommendations.service import build_image_url, get_recommendation_engine
from database.models import Product, User, get_db

router = APIRouter(prefix="/api/recommendations", tags=["recommendations"])


@router.post("/similar/upload", response_model=SimilarSearchResponse)
async def similar_by_upload(
    file: UploadFile = File(...),
    top_k: int = Query(default=12, ge=1, le=40),
    backend: str = Query(default="hybrid", pattern="^(hybrid|clip|resnet)$"),
    gender: Optional[str] = Query(default=None),
    category: Optional[str] = Query(default=None),
    colour: Optional[str] = Query(default=None),
    user: Optional[User] = Depends(get_optional_user),
    db: Session = Depends(get_db),
) -> SimilarSearchResponse:
    settings = get_settings()
    saved_path, rgb = await validate_and_save_clothing_image(
        file, settings.resolve_path(settings.uploads_dir)
    )
    rel_url = build_image_url(saved_path.relative_to(PROJECT_ROOT).as_posix())

    engine = get_recommendation_engine()
    clip_vec, res_vec, attrs = engine.analyze_image(rgb)
    return engine.find_similar(
        db=db,
        clip_vec=clip_vec,
        resnet_vec=res_vec,
        attrs=attrs,
        user=user,
        top_k=top_k,
        backend=backend,
        gender=gender,
        category=category,
        colour=colour,
        query_image_url=rel_url,
    )


@router.get("/similar/{product_id}", response_model=SimilarSearchResponse)
def similar_by_product(
    product_id: int,
    top_k: int = Query(default=12, ge=1, le=40),
    backend: str = Query(default="hybrid", pattern="^(hybrid|clip|resnet)$"),
    gender: Optional[str] = Query(default=None),
    category: Optional[str] = Query(default=None),
    colour: Optional[str] = Query(default=None),
    user: Optional[User] = Depends(get_optional_user),
    db: Session = Depends(get_db),
) -> SimilarSearchResponse:
    product = db.get(Product, product_id)
    if product is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Product not found.")

    engine = get_recommendation_engine()
    clip_vec = (
        engine.vector_index.get_clip_vector_by_embedding_index(product.embedding_index)
        if product.embedding_index is not None
        else None
    )
    res_vec = None
    img_full = PROJECT_ROOT / product.image_path
    if clip_vec is None or backend in ("hybrid", "resnet"):
        if img_full.exists():
            with Image.open(img_full) as im:
                c2, r2 = engine.pipeline.extract_image(im.convert("RGB"))
                if clip_vec is None:
                    clip_vec = c2
                res_vec = r2

    attrs = engine.attributes_from_product(product)
    return engine.find_similar(
        db=db,
        clip_vec=clip_vec,
        resnet_vec=res_vec,
        attrs=attrs,
        user=user,
        top_k=top_k,
        backend=backend,
        gender=gender,
        category=category,
        colour=colour,
        exclude_product_id=product.id,
        query_image_url=build_image_url(product.image_path),
    )


@router.post("/outfits/upload", response_model=MatchingOutfitResponse)
async def outfits_by_upload(
    file: UploadFile = File(...),
    items_per_slot: int = Query(default=4, ge=1, le=10),
    user: Optional[User] = Depends(get_optional_user),
    db: Session = Depends(get_db),
) -> MatchingOutfitResponse:
    settings = get_settings()
    saved_path, rgb = await validate_and_save_clothing_image(
        file, settings.resolve_path(settings.uploads_dir)
    )
    rel_url = build_image_url(saved_path.relative_to(PROJECT_ROOT).as_posix())

    engine = get_recommendation_engine()
    _, _, attrs = engine.analyze_image(rgb)
    return engine.recommend_outfits(
        db=db,
        attrs=attrs,
        user=user,
        items_per_slot=items_per_slot,
        query_image_url=rel_url,
    )


@router.get("/outfits/{product_id}", response_model=MatchingOutfitResponse)
def outfits_by_product(
    product_id: int,
    items_per_slot: int = Query(default=4, ge=1, le=10),
    user: Optional[User] = Depends(get_optional_user),
    db: Session = Depends(get_db),
) -> MatchingOutfitResponse:
    product = db.get(Product, product_id)
    if product is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Product not found.")
    engine = get_recommendation_engine()
    attrs = engine.attributes_from_product(product)
    return engine.recommend_outfits(
        db=db,
        attrs=attrs,
        user=user,
        anchor_product=product,
        items_per_slot=items_per_slot,
        query_image_url=build_image_url(product.image_path),
    )


@router.get("/personalized", response_model=List[SimilarProductOut])
def personalized_feed(
    limit: int = Query(default=16, ge=1, le=40),
    user: Optional[User] = Depends(get_optional_user),
    db: Session = Depends(get_db),
) -> List[SimilarProductOut]:
    engine = get_recommendation_engine()
    return engine.recommend_personalized(db=db, user=user, limit=limit)
