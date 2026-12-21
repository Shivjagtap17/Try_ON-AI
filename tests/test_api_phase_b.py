"""End-to-end API integration tests for Phase B (auth, preferences, catalogue, CLIP+ResNet50, outfits)."""

from __future__ import annotations

import io
import os
import uuid
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image
from sqlalchemy import select

os.environ.setdefault("HF_HUB_OFFLINE", "1")

from backend.main import app  # noqa: E402
from database.models import Product, SessionLocal, User, init_db  # noqa: E402


def _ensure_at_least_one_product() -> None:
    init_db()
    db = SessionLocal()
    try:
        if db.query(Product).count() > 0:
            return
        sample_dir = Path("datasets/recommendation/images")
        sample_dir.mkdir(parents=True, exist_ok=True)
        samples = [
            ("t1", "Navy Casual Shirt", "Men", "Apparel", "Topwear", "Shirts", "Navy Blue", "Casual", (28, 42, 74)),
            ("t2", "Beige Chino Trousers", "Men", "Apparel", "Bottomwear", "Trousers", "Beige", "Casual", (212, 194, 163)),
            ("t3", "White Leather Sneakers", "Men", "Footwear", "Shoes", "Casual Shoes", "White", "Casual", (240, 240, 240)),
        ]
        for ext_id, name, gen, mcat, scat, art, col, use, rgb in samples:
            p_img = sample_dir / f"{ext_id}.jpg"
            if not p_img.exists():
                Image.new("RGB", (64, 64), rgb).save(p_img)
            db.add(
                Product(
                    external_id=ext_id,
                    name=name,
                    gender=gen,
                    master_category=mcat,
                    sub_category=scat,
                    article_type=art,
                    base_colour=col,
                    season="Summer",
                    usage=use,
                    image_path=f"datasets/recommendation/images/{ext_id}.jpg",
                    dominant_hex=f"#{rgb[0]:02x}{rgb[1]:02x}{rgb[2]:02x}",
                )
            )
        db.commit()
    finally:
        db.close()


def test_phase_b_end_to_end() -> None:
    _ensure_at_least_one_product()
    unique_user = f"pytest_{uuid.uuid4().hex[:8]}"

    with TestClient(app) as client:
        # 1. Health & Index check
        health = client.get("/api/health")
        assert health.status_code == 200
        hdata = health.json()
        assert hdata["status"] == "ok"
        assert hdata["vector_index_ready"] is True
        assert hdata["indexed_products"] > 0

        # 2. Catalogue search & filter (find a Shirt)
        cat = client.get("/api/products?article_type=Shirts&page=1&page_size=5")
        assert cat.status_code == 200
        shirts = cat.json()["items"]
        assert len(shirts) > 0
        shirt_id = shirts[0]["id"]
        shirt_img_url = shirts[0]["image_url"]

        # Verify static image serves properly
        img_res = client.get(shirt_img_url)
        assert img_res.status_code == 200

        # 3. Similar Clothing search (hybrid + resnet baseline)
        sim_h = client.get(f"/api/recommendations/similar/{shirt_id}?backend=hybrid&top_k=6")
        assert sim_h.status_code == 200
        assert len(sim_h.json()["results"]) == 6

        sim_r = client.get(f"/api/recommendations/similar/{shirt_id}?backend=resnet&top_k=4")
        assert sim_r.status_code == 200
        assert len(sim_r.json()["results"]) == 4

        # 4. Matching Outfit recommendation (must return complementary slots, not Shirts)
        outfit = client.get(f"/api/recommendations/outfits/{shirt_id}?items_per_slot=3")
        assert outfit.status_code == 200
        slots = outfit.json()["outfit_slots"]
        assert "bottomwear" in slots
        assert "footwear" in slots
        assert len(slots["bottomwear"]) > 0
        assert len(slots["footwear"]) > 0

        # 5. Auth, Preferences, Saved, Like/Dislike, Personalized feed
        reg = client.post(
            "/api/auth/register",
            json={
                "email": f"{unique_user}@example.com",
                "username": unique_user,
                "password": "TestPassword123!",
                "full_name": "Pytest Stylist",
            },
        )
        assert reg.status_code == 201
        token = reg.json()["access_token"]
        headers = {"Authorization": f"Bearer {token}"}

        pref_put = client.put(
            "/api/users/preferences",
            headers=headers,
            json={
                "preferred_categories": ["Trousers", "Casual Shoes"],
                "favourite_colours": ["Beige", "Navy Blue"],
                "preferred_styles": ["Casual"],
                "gender_preference": "Men",
            },
        )
        assert pref_put.status_code == 200
        assert "Beige" in pref_put.json()["favourite_colours"]

        save_res = client.post(f"/api/users/saved/{shirt_id}", headers=headers)
        assert save_res.status_code == 201

        like_res = client.post(
            "/api/users/interactions",
            headers=headers,
            json={"product_id": shirt_id, "sentiment": "like"},
        )
        assert like_res.status_code == 200

        pers = client.get("/api/recommendations/personalized?limit=8", headers=headers)
        assert pers.status_code == 200
        assert len(pers.json()) == 8

        # 6. Upload clothing photo (valid JPEG + invalid GIF)
        buf = io.BytesIO(img_res.content)
        up_sim = client.post(
            "/api/recommendations/similar/upload?backend=hybrid&top_k=5",
            files={"file": ("query.jpg", buf, "image/jpeg")},
        )
        assert up_sim.status_code == 200
        assert up_sim.json()["query_attributes"]["base_colour"] != ""
        assert len(up_sim.json()["results"]) == 5

        buf2 = io.BytesIO(img_res.content)
        up_out = client.post(
            "/api/recommendations/outfits/upload?items_per_slot=2",
            files={"file": ("query.jpg", buf2, "image/jpeg")},
        )
        assert up_out.status_code == 200
        assert len(up_out.json()["outfit_slots"]) >= 2

        bad_res = client.post(
            "/api/recommendations/similar/upload",
            files={"file": ("bad.gif", io.BytesIO(b"GIF89a"), "image/gif")},
        )
        assert bad_res.status_code == 400

    # Clean up temporary test user
    db = SessionLocal()
    try:
        u = db.scalar(select(User).where(User.username == unique_user))
        if u is not None:
            db.delete(u)
            db.commit()
    finally:
        db.close()
