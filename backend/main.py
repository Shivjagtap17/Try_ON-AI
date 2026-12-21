"""TRY ON FastAPI Application Entrypoint."""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from backend.api.routes_auth import router as auth_router
from backend.api.routes_avatar import router as avatar_router
from backend.api.routes_products import router as products_router
from backend.api.routes_recommendations import router as recommendations_router
from backend.api.routes_users import router as users_router
from backend.core.config import get_settings
from backend.recommendations.service import get_recommendation_engine
from database.models import init_db


@asynccontextmanager
async def lifespan(_app: FastAPI):
    settings = get_settings()
    settings.ensure_directories()
    init_db()
    get_recommendation_engine()
    yield


def create_app() -> FastAPI:
    settings = get_settings()
    settings.ensure_directories()

    app = FastAPI(
        title="TRY ON API",
        description="AI Fashion Recommendation & 3D Avatar Generation Platform",
        version="1.0.0",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origin_list,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Static media mounts for dataset images and user uploads
    dataset_dir = settings.resolve_path(settings.recommendation_dataset_dir)
    uploads_dir = settings.resolve_path(settings.uploads_dir)
    avatars_dir = settings.resolve_path(settings.avatars_dir)
    garments_dir = settings.resolve_path(settings.garments_dir)

    app.mount("/media/dataset", StaticFiles(directory=str(dataset_dir)), name="media-dataset")
    app.mount("/media/uploads", StaticFiles(directory=str(uploads_dir)), name="media-uploads")
    app.mount("/media/avatars", StaticFiles(directory=str(avatars_dir)), name="media-avatars")
    app.mount("/media/garments", StaticFiles(directory=str(garments_dir)), name="media-garments")

    app.include_router(auth_router)
    app.include_router(users_router)
    app.include_router(products_router)
    app.include_router(recommendations_router)
    app.include_router(avatar_router)

    @app.get("/api/health")
    def health() -> dict:
        engine = get_recommendation_engine()
        return {
            "status": "ok",
            "app": settings.app_name,
            "vector_index_ready": engine.vector_index.is_ready(),
            "indexed_products": len(engine.vector_index.product_ids),
        }

    return app


app = create_app()
