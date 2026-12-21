"""Pydantic schemas for TRY ON API endpoints."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, ConfigDict, EmailStr, Field


class UserRegisterRequest(BaseModel):
    email: EmailStr
    username: str = Field(min_length=3, max_length=50)
    password: str = Field(min_length=6, max_length=128)
    full_name: str = ""


class UserLoginRequest(BaseModel):
    username_or_email: str
    password: str


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    user: "UserOut"


class UserOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    email: str
    username: str
    full_name: str
    created_at: datetime


class UserPreferenceSchema(BaseModel):
    preferred_categories: List[str] = Field(default_factory=list)
    favourite_colours: List[str] = Field(default_factory=list)
    preferred_styles: List[str] = Field(default_factory=list)
    gender_preference: str = "All"


class ProductOut(BaseModel):
    id: int
    external_id: str
    name: str
    gender: str
    master_category: str
    sub_category: str
    article_type: str
    base_colour: str
    season: str
    year: Optional[int] = None
    usage: str
    image_url: str
    dominant_hex: str
    attributes: Dict[str, Any] = Field(default_factory=dict)


class CatalogPageOut(BaseModel):
    items: List[ProductOut]
    total: int
    page: int
    page_size: int
    facets: Dict[str, List[str]] = Field(default_factory=dict)


class SimilarProductOut(BaseModel):
    product: ProductOut
    similarity_score: float
    personalized_score: float
    reasons: List[str] = Field(default_factory=list)


class DetectedClothingAttributes(BaseModel):
    article_type: str
    sub_category: str
    master_category: str
    category_confidence: float = 0.0
    base_colour: str
    secondary_colour: Optional[str] = None
    dominant_hex: str = "#000000"
    palette_hexes: List[str] = Field(default_factory=list)
    usage: str = "Casual"
    usage_confidence: float = 0.0
    season: str = "All"
    pattern: str = "Solid"
    gender: str = "Unisex"


class SimilarSearchResponse(BaseModel):
    query_attributes: DetectedClothingAttributes
    query_image_url: Optional[str] = None
    backend_used: str
    results: List[SimilarProductOut]


class OutfitItemOut(BaseModel):
    product: ProductOut
    slot: str
    compatibility_score: float
    personalized_score: float
    reasons: List[str] = Field(default_factory=list)


class MatchingOutfitResponse(BaseModel):
    anchor_attributes: DetectedClothingAttributes
    anchor_product: Optional[ProductOut] = None
    query_image_url: Optional[str] = None
    outfit_slots: Dict[str, List[OutfitItemOut]]
    styling_summary: str


class InteractionRequest(BaseModel):
    product_id: int
    sentiment: str = Field(pattern="^(like|dislike|clear)$")


class InteractionStateOut(BaseModel):
    saved_ids: List[int]
    liked_ids: List[int]
    disliked_ids: List[int]


class ViewValidationOut(BaseModel):
    view: str
    passed: bool
    score: float
    resolution: List[int]
    brightness: float
    sharpness: float
    foreground_ratio: float
    full_body_visible: bool
    issues: List[str] = Field(default_factory=list)
    guidance: List[str] = Field(default_factory=list)


class MultiViewValidationResponse(BaseModel):
    all_passed: bool
    views: Dict[str, ViewValidationOut]


class AvatarOut(BaseModel):
    id: int
    name: str
    model_backend: str
    glb_url: str
    obj_url: str
    measurements: Dict[str, float]
    reconstruction_confidence: float
    metadata: Dict[str, Any] = Field(default_factory=dict)
    created_at: datetime


class MGNSubjectOut(BaseModel):
    part: str
    subject_id: str
    gender: str
    betas: List[float]
    garments: List[str]
    has_scan: bool
    has_smpl_registered: bool
    has_textures: bool
    has_segmentation: bool
    scan_label_counts: Dict[str, int]
    license_notice: str


class MGNExportOut(BaseModel):
    part: str
    subject_id: str
    body_glb_url: Optional[str] = None
    garment_glb_urls: Dict[str, str]
    registration: Dict[str, Any]
    license_notice: str
