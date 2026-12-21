"""Dataset ingestion & AI feature indexing pipeline for Phase 1 Fashion Recommendation.

Supports:
1. Using existing local `datasets/recommendation/styles.csv` + `images/*.jpg`
2. Downloading `ashraq/fashion-product-images-small` (~271 MB Parquet, ~44,072 items)
   from Hugging Face if local files are missing.
3. Populating SQLAlchemy `Product` records and building GPU/CPU-batched FAISS indices
   (CLIP ViT-B/32 + ResNet50 baseline) plus CIELAB dominant colours.
"""

from __future__ import annotations

import argparse
import io
import logging
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ai_engine.feature_extraction.extractors import FashionFeaturePipeline  # noqa: E402
from ai_engine.image_classification.attributes import (  # noqa: E402
    FASHION_COLOR_PALETTE,
    extract_dominant_colors,
)
from ai_engine.outfit_matching.vector_store import FashionVectorIndex  # noqa: E402
from backend.core.config import get_settings  # noqa: E402
from database.models import Product, SessionLocal, init_db  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("ingest_fashion")

HF_DATASET_REPO = "ashraq/fashion-product-images-small"


def download_kaggle_fashion_dataset(target_dir: Path) -> Path:
    """Download paramaggarwal/fashion-product-images-small via kagglehub into target_dir."""
    import shutil
    import kagglehub

    os.environ.setdefault("KAGGLEHUB_CACHE", str(PROJECT_ROOT / ".cache" / "kagglehub"))
    logger.info("Downloading paramaggarwal/fashion-product-images-small (~565 MB) via kagglehub...")
    cached_path = Path(kagglehub.dataset_download("paramaggarwal/fashion-product-images-small"))

    # Locate styles.csv and images/ inside cached download (may be in root or myntradataset/)
    src_styles = cached_path / "styles.csv"
    src_images = cached_path / "images"
    if not src_styles.exists():
        found_styles = list(cached_path.rglob("styles.csv"))
        if not found_styles:
            raise FileNotFoundError(f"styles.csv not found inside {cached_path}")
        src_styles = found_styles[0]
        src_images = src_styles.parent / "images"

    target_dir.mkdir(parents=True, exist_ok=True)
    dest_styles = target_dir / "styles.csv"
    dest_images = target_dir / "images"

    if not dest_styles.exists():
        shutil.copy2(src_styles, dest_styles)
    if not dest_images.exists() or not any(dest_images.iterdir()):
        logger.info("Copying images from %s to %s...", src_images, dest_images)
        shutil.copytree(src_images, dest_images, dirs_exist_ok=True)

    logger.info("Fashion dataset ready at %s", target_dir)
    return dest_styles


def _safe_str(val: Any, default: str) -> str:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return default
    s = str(val).strip()
    return s if s and s.lower() != "nan" else default


def _safe_int(val: Any) -> Optional[int]:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return None
    try:
        return int(float(val))
    except (ValueError, TypeError):
        return None


def _color_hex_from_name(name: str) -> str:
    rgb = FASHION_COLOR_PALETTE.get(name)
    if rgb:
        return f"#{rgb[0]:02x}{rgb[1]:02x}{rgb[2]:02x}"
    extras = {
        "Silver": "#c0c0c0",
        "Gold": "#d4af37",
        "Rust": "#b7410e",
        "Peach": "#ffcba4",
        "Lavender": "#b57edc",
        "Magenta": "#c21e56",
        "Burgundy": "#800020",
        "Khaki": "#c3b091",
        "Mustard": "#e1ad01",
        "Turquoise Blue": "#00ced1",
    }
    return extras.get(name, "#4b5563")


def ingest_and_index(
    dataset_dir: Path,
    max_items: Optional[int] = None,
    batch_size: int = 64,
    download_if_missing: bool = True,
    extract_colors: bool = False,
) -> int:
    """Ingest `styles.csv` + `images/` into DB and build CLIP + ResNet50 FAISS indices."""
    settings = get_settings()
    init_db()

    styles_csv = dataset_dir / "styles.csv"
    images_dir = dataset_dir / "images"

    if not styles_csv.exists() or not images_dir.exists() or not any(images_dir.iterdir()):
        if not download_if_missing:
            raise FileNotFoundError(
                f"Dataset not found at {dataset_dir}. Place styles.csv and images/*.jpg there."
            )
        download_kaggle_fashion_dataset(dataset_dir)

    df = pd.read_csv(styles_csv, on_bad_lines="skip")
    # Prioritize Apparel, Footwear, Accessories for fashion relevance
    fashion_cats = {"Apparel", "Footwear", "Accessories"}
    if "masterCategory" in df.columns:
        df = df[df["masterCategory"].isin(fashion_cats)].copy()

    # Keep only rows with existing image files
    df["id_str"] = df["id"].astype(str).str.strip()
    df["img_file"] = df["id_str"].apply(lambda pid: images_dir / f"{pid}.jpg")
    df = df[df["img_file"].apply(lambda p: p.exists())].copy()

    if max_items and max_items > 0 and len(df) > max_items:
        # Stratified balanced subset across subCategory so outfits & accessories are well represented
        shuffled = df.sample(frac=1.0, random_state=42)
        per_cat = max(1, max_items // max(1, int(shuffled["subCategory"].nunique())))
        counts: Dict[str, int] = {}
        keep_idx: List[Any] = []
        rest_idx: List[Any] = []
        for idx, sub in zip(shuffled.index, shuffled["subCategory"].astype(str)):
            c = counts.get(sub, 0)
            if c < per_cat:
                keep_idx.append(idx)
                counts[sub] = c + 1
            else:
                rest_idx.append(idx)
        df = shuffled.loc[(keep_idx + rest_idx)[:max_items]].copy()

    df = df.reset_index(drop=True)
    logger.info("Preparing to ingest %d valid fashion items...", len(df))

    db = SessionLocal()
    try:
        # Clear existing catalog cleanly if rebuilding index
        db.query(Product).delete()
        db.commit()

        pipeline = FashionFeaturePipeline(
            device=settings.ai_device,
            enable_resnet=settings.enable_resnet_baseline,
            enable_clip=settings.enable_clip_model,
            clip_model_name=settings.clip_model_name,
            clip_pretrained=settings.clip_pretrained,
        )
        logger.info(
            "Using AI device: %s (CUDA=%s, VRAM=%d MB)",
            pipeline.device_info.name,
            pipeline.device_info.is_cuda,
            pipeline.device_info.vram_mb,
        )

        image_paths = df["img_file"].tolist()
        clip_chunks: List[np.ndarray] = []
        resnet_chunks: List[np.ndarray] = []
        ordered_product_ids: List[int] = []
        emb_idx = 0

        for valid_indices, clip_vecs, res_vecs in tqdm(
            pipeline.iter_batches(image_paths, batch_size=batch_size),
            total=(len(image_paths) + batch_size - 1) // batch_size,
            desc="Extracting features",
        ):
            products_batch: List[Product] = []
            for local_i, row_idx in enumerate(valid_indices):
                row = df.iloc[row_idx]
                img_path: Path = row["img_file"]
                rel_img = img_path.relative_to(PROJECT_ROOT).as_posix()

                base_col = _safe_str(row.get("baseColour"), "Unknown")
                dominant_hex = _color_hex_from_name(base_col)
                extra_attrs: Dict[str, Any] = {}
                if extract_colors:
                    try:
                        with Image.open(img_path) as im:
                            cinfo = extract_dominant_colors(im)
                        dominant_hex = cinfo.dominant_hex
                        extra_attrs = {
                            "palette_hexes": cinfo.palette_hexes,
                            "secondary_colour": cinfo.secondary_colour,
                            "is_neutral": cinfo.is_neutral,
                        }
                    except Exception:
                        pass

                p = Product(
                    external_id=_safe_str(row["id_str"], f"item-{row_idx}"),
                    name=_safe_str(row.get("productDisplayName"), f"Fashion Item {row['id_str']}"),
                    gender=_safe_str(row.get("gender"), "Unisex"),
                    master_category=_safe_str(row.get("masterCategory"), "Apparel"),
                    sub_category=_safe_str(row.get("subCategory"), "Topwear"),
                    article_type=_safe_str(row.get("articleType"), "Shirts"),
                    base_colour=base_col,
                    season=_safe_str(row.get("season"), "All"),
                    year=_safe_int(row.get("year")),
                    usage=_safe_str(row.get("usage"), "Casual"),
                    image_path=rel_img,
                    dominant_hex=dominant_hex,
                    embedding_index=emb_idx,
                )
                p.attributes = extra_attrs
                products_batch.append(p)
                emb_idx += 1

            db.add_all(products_batch)
            db.flush()
            ordered_product_ids.extend([p.id for p in products_batch])
            db.commit()

            if clip_vecs is not None:
                clip_chunks.append(clip_vecs)
            if res_vecs is not None:
                resnet_chunks.append(res_vecs)

        clip_all = np.vstack(clip_chunks) if clip_chunks else None
        res_all = np.vstack(resnet_chunks) if resnet_chunks else None

        vector_index = FashionVectorIndex(settings.resolve_path(settings.indices_dir))
        vector_index.build_and_save(
            product_ids=ordered_product_ids,
            clip_embeddings=clip_all,
            resnet_embeddings=res_all,
        )
        logger.info("Ingestion & indexing complete: %d products indexed.", len(ordered_product_ids))
        return len(ordered_product_ids)
    finally:
        db.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest fashion dataset & build FAISS indices")
    parser.add_argument("--max-items", type=int, default=0, help="Limit items (0 = all)")
    parser.add_argument("--batch-size", type=int, default=64, help="GPU/CPU batch size")
    parser.add_argument("--no-download", action="store_true", help="Fail if dataset is missing")
    parser.add_argument("--extract-colors", action="store_true", help="Run per-image KMeans CIELAB palette extraction")
    args = parser.parse_args()

    settings = get_settings()
    ingest_and_index(
        dataset_dir=settings.resolve_path(settings.recommendation_dataset_dir),
        max_items=args.max_items if args.max_items > 0 else None,
        batch_size=args.batch_size,
        download_if_missing=not args.no_download,
        extract_colors=args.extract_colors,
    )


if __name__ == "__main__":
    main()
