# TRY ON — Architecture, Technical Decisions & Hardware Optimization

## 1. Platform Architecture Overview

TRY ON separates frontend presentation, REST orchestration, AI/CV inference, and dataset adapters into cleanly decoupled modules:

- **`frontend/`**: Next.js 15 (App Router, TypeScript, Tailwind CSS) with React Three Fiber + Three.js (`AvatarCanvas.tsx`) for interactive 3D rendering.
- **`backend/`**: FastAPI + Pydantic v2 + SQLAlchemy 2.0 + JWT (`python-jose` + `passlib[bcrypt]`).
- **`ai_engine/`**:
  - `feature_extraction/`: GPU-accelerated PyTorch `ResNet50Extractor` (preserving the original `main.py`/`app.py` baseline) + `CLIPExtractor` (`open_clip` `ViT-B-32`).
  - `image_classification/`: Background-suppressed OpenCV KMeans CIELAB colour extraction + zero-shot CLIP attribute classification.
  - `outfit_matching/`: `FashionVectorIndex` (FAISS `IndexFlatIP` with automatic NumPy memory-mapped cosine fallback), slot-based `compatibility.py`, and preference/centroid `personalization.py`.
  - `pose_estimation/`: MediaPipe Tasks `PoseLandmarker` (`pose_landmarker_lite.task`, 33-point 2D + world landmarks).
  - `human_segmentation/`: MediaPipe Tasks `ImageSegmenter` (`selfie_segmenter.tflite`) + multi-view (`front`, `side`, `back`) resolution/lighting/sharpness/framing/angle validator.
  - `avatar_reconstruction/`: Multi-view differentiable PyTorch fitting of **Anny** (`naver/anny`, Apache 2.0) optimizing semantic phenotypes (`gender`, `age`, `muscle`, `weight`, `height`, `proportions`) against front/side/back landmarks and silhouette width slices.
  - `mesh_processing/`: `trimesh`-based Z-up to Y-up normalization, floor alignment (`Y=0`), metric scaling, smooth normals, GLB + OBJ export, and decoupled `_mounts.json` joint metadata.
- **`datasets/`**:
  - `ingest_fashion.py`: Downloads/ingests Kaggle `fashion-product-images-small` (`styles.csv` + `images/*.jpg`) and builds batch-extracted FAISS indices without loading all images into RAM.
  - `mgn_inspector.py`: Inspects local `Multi-Garmentdataset` (Part 1, 96 subjects) and `Multi-Garmentdataset_02` (Part 2, 100 subjects) and converts bodies and separate garments into GLBs for research preview.

---

## 2. Key Technical Decisions & Dependency Rationale

1. **PyTorch CUDA (`2.6.0+cu124`) instead of TensorFlow on Windows Python 3.12:**
   - Native TensorFlow GPU support on Windows ended after TF 2.10 (incompatible with Python 3.12). PyTorch 2.6 CUDA 12.4 runs natively on the **RTX 4050 Laptop GPU** for ResNet50, OpenCLIP, and Anny differentiable fitting.
2. **FAISS (`faiss-cpu`) + NumPy `mmap` fallback instead of `annoy`:**
   - `annoy` lacks official Python 3.12 Windows wheels and requires Visual Studio C++ Build Tools. `faiss-cpu` provides `cp312` Windows wheels and exact cosine similarity (`IndexFlatIP`), with an automatic NumPy `mmap` cosine fallback if Windows Application Control restricts native extensions.
3. **Anny (`naver/anny`, Apache 2.0) + Isolated MGN Adapter instead of SMPL/SHAPY/ECON:**
   - **Licensing:** SMPL, SMPL-X, and Multi-Garment Network (MGN) are restricted to **non-commercial research**. Anny is **Apache 2.0** (commercially permissive) and derives its shape space from MakeHuman + WHO anthropometry.
   - **Hardware:** SHAPY/ECON/SMPLer-X require 8–16 GB VRAM and Python 3.8–3.10; Anny + MediaPipe Tasks run comfortably inside **6 GB VRAM (RTX 4050)** and **Python 3.12 Windows**.
   - **Transparency:** Generated avatars carry explicit metadata stating they are parametric Anny reconstructions fitted to multi-view landmarks and silhouettes rather than raw 3D depth scans.
4. **SQLAlchemy with SQLite Dev Default & PostgreSQL Production Support:**
   - Out-of-the-box local startup uses `sqlite:///./database/tryon.db` while remaining schema-identical to PostgreSQL (`psycopg[binary]`) via `DATABASE_URL`.
5. **Disk & Memory Optimization (`D:\` Caches):**
   - Virtual environment, `pip`, `huggingface`, `torch`, `kagglehub`, `mediapipe`, and `anny` caches are placed inside the workspace on `D:\` to preserve `C:\` free space.

---

## 3. Hardware & VRAM Budget (ASUS TUF F16 — RTX 4050 6 GB / 16 GB RAM)

| Component | Peak VRAM | System RAM | Notes |
|---|---|---|---|
| ResNet50 + OpenCLIP ViT-B/32 (Inference) | ~0.9 GB | ~1.2 GB | Batch size 64–128 during indexing |
| FAISS / `clip_embeddings.npy` (10k–44k items) | 0 GB (CPU/mmap) | ~50–400 MB | Memory-mapped `.npy` avoids full preload |
| MediaPipe Pose + SelfieSegmenter | CPU (XNNPACK) | ~180 MB | < 100 ms per view |
| Anny Differentiable Multi-View Fitter | ~0.4 GB | ~350 MB | ~110 Adam iterations on 13,718 vertices |

---

## 4. Phase 3 Readiness (Future Virtual Garment Fitting)

- `AvatarCanvas.tsx` mounts `avatar_entity` and `garment_entities` as separate Three.js `<group>` nodes; clothing geometry is never merged into the avatar mesh.
- Every generated avatar writes `<slug>_mounts.json` containing metric bounding dimensions (`width`, `height`, `depth`), floor-aligned `Y=0` world coordinates, and transformed joint anchors (`pelvis`, `spine01..03`, `upperarm.L/R`, `thigh.L/R`, `shin.L/R`, `foot.L/R`) for future garment alignment, deformation, collision handling, and cloth simulation.
