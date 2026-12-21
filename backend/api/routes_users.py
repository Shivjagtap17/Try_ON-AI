"""User profile, preferences, saved wardrobe items, and like/dislike interactions."""

from __future__ import annotations

from typing import List

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.api.schemas import (
    InteractionRequest,
    InteractionStateOut,
    ProductOut,
    UserPreferenceSchema,
)
from backend.authentication.security import get_current_user
from backend.recommendations.service import product_to_out
from database.models import Product, SavedProduct, User, UserInteraction, UserPreference, get_db

router = APIRouter(prefix="/api/users", tags=["users"])


@router.get("/preferences", response_model=UserPreferenceSchema)
def get_preferences(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> UserPreferenceSchema:
    pref = db.scalar(select(UserPreference).where(UserPreference.user_id == current_user.id))
    if pref is None:
        return UserPreferenceSchema()
    return UserPreferenceSchema(
        preferred_categories=pref.preferred_categories,
        favourite_colours=pref.favourite_colours,
        preferred_styles=pref.preferred_styles,
        gender_preference=pref.gender_preference,
    )


@router.put("/preferences", response_model=UserPreferenceSchema)
def update_preferences(
    payload: UserPreferenceSchema,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> UserPreferenceSchema:
    pref = db.scalar(select(UserPreference).where(UserPreference.user_id == current_user.id))
    if pref is None:
        pref = UserPreference(user_id=current_user.id)
        db.add(pref)
    pref.preferred_categories = payload.preferred_categories
    pref.favourite_colours = payload.favourite_colours
    pref.preferred_styles = payload.preferred_styles
    pref.gender_preference = payload.gender_preference
    db.commit()
    db.refresh(pref)
    return UserPreferenceSchema(
        preferred_categories=pref.preferred_categories,
        favourite_colours=pref.favourite_colours,
        preferred_styles=pref.preferred_styles,
        gender_preference=pref.gender_preference,
    )


@router.get("/saved", response_model=List[ProductOut])
def list_saved_products(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> List[ProductOut]:
    rows = db.scalars(
        select(Product)
        .join(SavedProduct, SavedProduct.product_id == Product.id)
        .where(SavedProduct.user_id == current_user.id)
        .order_by(SavedProduct.created_at.desc())
    ).all()
    return [product_to_out(p) for p in rows]


@router.post("/saved/{product_id}", status_code=status.HTTP_201_CREATED)
def save_product(
    product_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> dict:
    prod = db.get(Product, product_id)
    if prod is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Product not found.")
    existing = db.scalar(
        select(SavedProduct).where(
            SavedProduct.user_id == current_user.id, SavedProduct.product_id == product_id
        )
    )
    if existing is None:
        db.add(SavedProduct(user_id=current_user.id, product_id=product_id))
        db.commit()
    return {"saved": True, "product_id": product_id}


@router.delete("/saved/{product_id}")
def unsave_product(
    product_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> dict:
    existing = db.scalar(
        select(SavedProduct).where(
            SavedProduct.user_id == current_user.id, SavedProduct.product_id == product_id
        )
    )
    if existing is not None:
        db.delete(existing)
        db.commit()
    return {"saved": False, "product_id": product_id}


@router.post("/interactions")
def record_interaction(
    payload: InteractionRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> dict:
    prod = db.get(Product, payload.product_id)
    if prod is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Product not found.")
    existing = db.scalar(
        select(UserInteraction).where(
            UserInteraction.user_id == current_user.id,
            UserInteraction.product_id == payload.product_id,
        )
    )
    if payload.sentiment == "clear":
        if existing is not None:
            db.delete(existing)
            db.commit()
        return {"product_id": payload.product_id, "sentiment": None}

    if existing is None:
        existing = UserInteraction(
            user_id=current_user.id, product_id=payload.product_id, sentiment=payload.sentiment
        )
        db.add(existing)
    else:
        existing.sentiment = payload.sentiment
    db.commit()
    return {"product_id": payload.product_id, "sentiment": payload.sentiment}


@router.get("/state", response_model=InteractionStateOut)
def get_user_interaction_state(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> InteractionStateOut:
    saved_ids = list(
        db.scalars(select(SavedProduct.product_id).where(SavedProduct.user_id == current_user.id)).all()
    )
    interactions = db.scalars(
        select(UserInteraction).where(UserInteraction.user_id == current_user.id)
    ).all()
    return InteractionStateOut(
        saved_ids=saved_ids,
        liked_ids=[i.product_id for i in interactions if i.sentiment == "like"],
        disliked_ids=[i.product_id for i in interactions if i.sentiment == "dislike"],
    )
