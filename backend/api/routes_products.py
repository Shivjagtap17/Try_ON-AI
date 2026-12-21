"""Product catalogue browsing, search, and facet filtering routes."""

from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy import func, or_, select
from sqlalchemy.orm import Session

from backend.api.schemas import CatalogPageOut, ProductOut
from backend.recommendations.service import product_to_out
from database.models import Product, get_db

router = APIRouter(prefix="/api/products", tags=["products"])


@router.get("", response_model=CatalogPageOut)
def list_products(
    q: Optional[str] = Query(default=None),
    gender: Optional[str] = Query(default=None),
    master_category: Optional[str] = Query(default=None),
    sub_category: Optional[str] = Query(default=None),
    article_type: Optional[str] = Query(default=None),
    base_colour: Optional[str] = Query(default=None),
    usage: Optional[str] = Query(default=None),
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=24, ge=1, le=100),
    db: Session = Depends(get_db),
) -> CatalogPageOut:
    stmt = select(Product)
    count_stmt = select(func.count(Product.id))

    filters = []
    if q and q.strip():
        like = f"%{q.strip()}%"
        filters.append(
            or_(
                Product.name.ilike(like),
                Product.article_type.ilike(like),
                Product.base_colour.ilike(like),
            )
        )
    if gender and gender != "All":
        filters.append(Product.gender == gender)
    if master_category and master_category != "All":
        filters.append(Product.master_category == master_category)
    if sub_category and sub_category != "All":
        filters.append(Product.sub_category == sub_category)
    if article_type and article_type != "All":
        filters.append(Product.article_type == article_type)
    if base_colour and base_colour != "All":
        filters.append(Product.base_colour == base_colour)
    if usage and usage != "All":
        filters.append(Product.usage == usage)

    if filters:
        stmt = stmt.where(*filters)
        count_stmt = count_stmt.where(*filters)

    total = int(db.scalar(count_stmt) or 0)
    rows = db.scalars(
        stmt.order_by(Product.id.asc()).offset((page - 1) * page_size).limit(page_size)
    ).all()

    facets = {
        "genders": sorted(db.scalars(select(Product.gender).distinct()).all()),
        "master_categories": sorted(db.scalars(select(Product.master_category).distinct()).all()),
        "article_types": sorted(db.scalars(select(Product.article_type).distinct()).all()),
        "colours": sorted(db.scalars(select(Product.base_colour).distinct()).all()),
        "usages": sorted(db.scalars(select(Product.usage).distinct()).all()),
    }

    return CatalogPageOut(
        items=[product_to_out(p) for p in rows],
        total=total,
        page=page,
        page_size=page_size,
        facets=facets,
    )


@router.get("/{product_id}", response_model=ProductOut)
def get_product(product_id: int, db: Session = Depends(get_db)) -> ProductOut:
    p = db.get(Product, product_id)
    if p is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Product not found.")
    return product_to_out(p)
