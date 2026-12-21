"""SQLAlchemy database engine, session management, and ORM models."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any, Generator

from sqlalchemy import (
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    UniqueConstraint,
    create_engine,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, relationship, sessionmaker

from backend.core.config import get_settings


class Base(DeclarativeBase):
    """Declarative base for all TRY ON ORM models."""


class User(Base):
    __tablename__ = "users"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    email: Mapped[str] = mapped_column(String(255), unique=True, index=True, nullable=False)
    username: Mapped[str] = mapped_column(String(100), unique=True, index=True, nullable=False)
    full_name: Mapped[str] = mapped_column(String(150), default="")
    hashed_password: Mapped[str] = mapped_column(String(255), nullable=False)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(timezone.utc)
    )

    preference: Mapped["UserPreference | None"] = relationship(
        back_populates="user", uselist=False, cascade="all, delete-orphan"
    )
    interactions: Mapped[list["UserInteraction"]] = relationship(
        back_populates="user", cascade="all, delete-orphan"
    )
    saved_products: Mapped[list["SavedProduct"]] = relationship(
        back_populates="user", cascade="all, delete-orphan"
    )
    avatars: Mapped[list["AvatarRecord"]] = relationship(
        back_populates="user", cascade="all, delete-orphan"
    )


class UserPreference(Base):
    __tablename__ = "user_preferences"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), unique=True)
    preferred_categories_json: Mapped[str] = mapped_column(Text, default="[]")
    favourite_colours_json: Mapped[str] = mapped_column(Text, default="[]")
    preferred_styles_json: Mapped[str] = mapped_column(Text, default="[]")
    gender_preference: Mapped[str] = mapped_column(String(50), default="All")
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        onupdate=lambda: datetime.now(timezone.utc),
    )

    user: Mapped["User"] = relationship(back_populates="preference")

    @property
    def preferred_categories(self) -> list[str]:
        return json.loads(self.preferred_categories_json or "[]")

    @preferred_categories.setter
    def preferred_categories(self, value: list[str]) -> None:
        self.preferred_categories_json = json.dumps(value)

    @property
    def favourite_colours(self) -> list[str]:
        return json.loads(self.favourite_colours_json or "[]")

    @favourite_colours.setter
    def favourite_colours(self, value: list[str]) -> None:
        self.favourite_colours_json = json.dumps(value)

    @property
    def preferred_styles(self) -> list[str]:
        return json.loads(self.preferred_styles_json or "[]")

    @preferred_styles.setter
    def preferred_styles(self, value: list[str]) -> None:
        self.preferred_styles_json = json.dumps(value)


class Product(Base):
    __tablename__ = "products"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    external_id: Mapped[str] = mapped_column(String(64), unique=True, index=True, nullable=False)
    name: Mapped[str] = mapped_column(String(255), index=True, nullable=False)
    gender: Mapped[str] = mapped_column(String(50), index=True, default="Unisex")
    master_category: Mapped[str] = mapped_column(String(100), index=True, default="Apparel")
    sub_category: Mapped[str] = mapped_column(String(100), index=True, default="Topwear")
    article_type: Mapped[str] = mapped_column(String(100), index=True, default="Shirts")
    base_colour: Mapped[str] = mapped_column(String(80), index=True, default="Unknown")
    season: Mapped[str] = mapped_column(String(50), default="All")
    year: Mapped[int | None] = mapped_column(Integer, nullable=True)
    usage: Mapped[str] = mapped_column(String(80), index=True, default="Casual")
    image_path: Mapped[str] = mapped_column(String(500), nullable=False)
    dominant_hex: Mapped[str] = mapped_column(String(16), default="#000000")
    attributes_json: Mapped[str] = mapped_column(Text, default="{}")
    embedding_index: Mapped[int | None] = mapped_column(Integer, index=True, nullable=True)

    @property
    def attributes(self) -> dict[str, Any]:
        return json.loads(self.attributes_json or "{}")

    @attributes.setter
    def attributes(self, value: dict[str, Any]) -> None:
        self.attributes_json = json.dumps(value)


class SavedProduct(Base):
    __tablename__ = "saved_products"
    __table_args__ = (UniqueConstraint("user_id", "product_id", name="uq_user_saved_product"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), index=True)
    product_id: Mapped[int] = mapped_column(ForeignKey("products.id", ondelete="CASCADE"), index=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(timezone.utc)
    )

    user: Mapped["User"] = relationship(back_populates="saved_products")
    product: Mapped["Product"] = relationship()


class UserInteraction(Base):
    __tablename__ = "user_interactions"
    __table_args__ = (UniqueConstraint("user_id", "product_id", name="uq_user_interaction"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), index=True)
    product_id: Mapped[int] = mapped_column(ForeignKey("products.id", ondelete="CASCADE"), index=True)
    sentiment: Mapped[str] = mapped_column(String(20), nullable=False)  # 'like' or 'dislike'
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(timezone.utc)
    )

    user: Mapped["User"] = relationship(back_populates="interactions")
    product: Mapped["Product"] = relationship()


class AvatarRecord(Base):
    """Avatar metadata table (populated in Phase C, schema prepared now)."""

    __tablename__ = "avatars"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, index=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), index=True)
    name: Mapped[str] = mapped_column(String(120), default="My Avatar")
    model_backend: Mapped[str] = mapped_column(String(80), default="anny")
    glb_path: Mapped[str] = mapped_column(String(500), nullable=False)
    obj_path: Mapped[str] = mapped_column(String(500), default="")
    measurements_json: Mapped[str] = mapped_column(Text, default="{}")
    reconstruction_confidence: Mapped[float] = mapped_column(Float, default=0.0)
    metadata_json: Mapped[str] = mapped_column(Text, default="{}")
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(timezone.utc)
    )

    user: Mapped["User"] = relationship(back_populates="avatars")


def _build_engine():
    settings = get_settings()
    connect_args = {"check_same_thread": False} if settings.database_url.startswith("sqlite") else {}
    return create_engine(settings.database_url, connect_args=connect_args, future=True)


engine = _build_engine()
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine, future=True)


def init_db() -> None:
    """Create all database tables."""
    Base.metadata.create_all(bind=engine)


def get_db() -> Generator[Session, None, None]:
    """FastAPI dependency yielding a SQLAlchemy session."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
