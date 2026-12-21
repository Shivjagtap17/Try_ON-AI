"""Centralized configuration for the TRY ON platform."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import List

from pydantic_settings import BaseSettings, SettingsConfigDict


PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    """Application settings loaded from environment variables and `.env`."""

    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "TRY ON"
    app_env: str = "development"
    debug: bool = True

    api_host: str = "127.0.0.1"
    api_port: int = 8000
    cors_origins: str = "http://localhost:3000,http://127.0.0.1:3000"

    jwt_secret_key: str = "tryon-dev-secret-change-in-production"
    jwt_algorithm: str = "HS256"
    jwt_expire_minutes: int = 60 * 24 * 7

    database_url: str = f"sqlite:///{(PROJECT_ROOT / 'database' / 'tryon.db').as_posix()}"

    datasets_dir: Path = PROJECT_ROOT / "datasets"
    recommendation_dataset_dir: Path = PROJECT_ROOT / "datasets" / "recommendation"
    mgn_part1_dir: Path = PROJECT_ROOT / "Multi-Garmentdataset" / "Multi-Garment_dataset"
    mgn_part2_dir: Path = PROJECT_ROOT / "Multi-Garmentdataset_02" / "Multi-Garment_dataset_02"

    assets_dir: Path = PROJECT_ROOT / "assets"
    indices_dir: Path = PROJECT_ROOT / "assets" / "indices"
    uploads_dir: Path = PROJECT_ROOT / "assets" / "uploads"
    avatars_dir: Path = PROJECT_ROOT / "assets" / "avatars"
    garments_dir: Path = PROJECT_ROOT / "assets" / "garments"
    textures_dir: Path = PROJECT_ROOT / "assets" / "textures"

    ai_device: str = "auto"
    ai_batch_size: int = 32
    clip_model_name: str = "ViT-B-32"
    clip_pretrained: str = "laion2b_s34b_b79k"
    enable_resnet_baseline: bool = True
    enable_clip_model: bool = True

    hf_home: Path = PROJECT_ROOT / ".cache" / "huggingface"
    torch_home: Path = PROJECT_ROOT / ".cache" / "torch"
    anny_cache_dir: Path = PROJECT_ROOT / ".cache" / "anny"
    mediapipe_models_dir: Path = PROJECT_ROOT / ".cache" / "mediapipe"

    def resolve_path(self, path: Path) -> Path:
        """Resolve relative paths against the project root."""
        return path if path.is_absolute() else (PROJECT_ROOT / path).resolve()

    @property
    def cors_origin_list(self) -> List[str]:
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]

    def ensure_directories(self) -> None:
        """Create required runtime directories if they do not exist."""
        for p in (
            self.resolve_path(self.datasets_dir),
            self.resolve_path(self.recommendation_dataset_dir),
            self.resolve_path(self.assets_dir),
            self.resolve_path(self.indices_dir),
            self.resolve_path(self.uploads_dir),
            self.resolve_path(self.avatars_dir),
            self.resolve_path(self.garments_dir),
            self.resolve_path(self.textures_dir),
            PROJECT_ROOT / "database",
            self.resolve_path(self.hf_home),
            self.resolve_path(self.torch_home),
            self.resolve_path(self.anny_cache_dir),
            self.resolve_path(self.mediapipe_models_dir),
        ):
            p.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault("HF_HOME", str(self.resolve_path(self.hf_home)))
        os.environ.setdefault("TORCH_HOME", str(self.resolve_path(self.torch_home)))
        os.environ.setdefault("ANNY_CACHE_DIR", str(self.resolve_path(self.anny_cache_dir)))


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    settings = Settings()
    settings.ensure_directories()
    return settings
