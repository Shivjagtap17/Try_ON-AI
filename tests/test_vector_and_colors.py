"""Unit tests for colour extraction and FAISS vector store."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from ai_engine.image_classification.attributes import extract_dominant_colors
from ai_engine.outfit_matching.vector_store import FashionVectorIndex


def test_extract_dominant_colors_ignores_white_studio_background() -> None:
    img = Image.new("RGB", (128, 128), (255, 255, 255))
    # Draw navy blue garment rectangle in center
    for y in range(28, 100):
        for x in range(32, 96):
            img.putpixel((x, y), (25, 42, 82))
    info = extract_dominant_colors(img)
    assert info.primary_colour in ("Navy Blue", "Blue", "Charcoal")
    assert info.dominant_hex.startswith("#")


def test_faiss_vector_index_roundtrip(tmp_path: Path) -> None:
    index = FashionVectorIndex(tmp_path)
    pids = [101, 102, 103]
    clip_embs = np.array(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.8, 0.6, 0.0, 0.0],
        ],
        dtype=np.float32,
    )
    index.build_and_save(pids, clip_embeddings=clip_embs)

    reloaded = FashionVectorIndex(tmp_path)
    assert reloaded.load() is True
    hits = reloaded.search_similar(
        clip_query=np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
        top_k=3,
        backend="clip",
    )
    assert hits[0][0] == 101
    assert hits[1][0] == 103
    assert hits[0][1] > hits[1][1] > hits[2][1]
