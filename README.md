# TRY ON — AI Fashion Recommendation & 3D Avatar Generation Platform

TRY ON is a modular fashion technology platform combining **Phase 1: AI Fashion Recommendation** (ResNet50 + OpenCLIP + FAISS + Outfit Compatibility + Personalization) and **Phase 2: Multi-View 3D Avatar Generation** (Guided Front/Side/Back Capture + MediaPipe Pose/Segmentation + Anny Parametric 3D Reconstruction + Three.js / React Three Fiber Viewer + Multi-Garment Network 3D Dataset Inspector).

> **Note:** The original ResNet50 + Annoy + Streamlit scripts (`app.py`, `main.py`, `test.py`, `open_pkl.py`, `file_names.pkl`) are preserved in the repository root for reference, while the upgraded full-stack platform lives in `ai_engine/`, `backend/`, `frontend/`, `datasets/`, `database/`, and `tests/`.

---

## Project Structure

```text
Try_ON-AI/
├── frontend/                   # Next.js 15, React 19, TypeScript, Tailwind, Three.js / R3F
├── backend/                    # FastAPI REST API, JWT auth, SQLAlchemy services
├── ai_engine/
│   ├── feature_extraction/     # PyTorch ResNet50 baseline + OpenCLIP ViT-B/32
│   ├── image_classification/   # CIELAB dominant color extraction + CLIP zero-shot attributes
│   ├── outfit_matching/        # FAISS/mmap search, colour+slot compatibility, personalization
│   ├── pose_estimation/        # MediaPipe PoseLandmarker (33-pt)
│   ├── human_segmentation/     # MediaPipe ImageSegmenter + multi-view quality validator
│   ├── avatar_reconstruction/  # Multi-view differentiable Anny (Apache 2.0) body fitter
│   └── mesh_processing/        # Trimesh normalization, GLB/OBJ export, garment mount points
├── datasets/
│   ├── ingest_fashion.py       # Fashion dataset download & GPU feature indexing
│   ├── mgn_inspector.py        # Multi-Garment Network (Part 1 & Part 2) GLB inspector
│   └── recommendation/         # styles.csv & images/*.jpg
├── database/                   # SQLAlchemy ORM models & SQLite dev database
├── assets/                     # Indexed vectors, uploads, generated avatars (GLB/OBJ), MGN previews
├── tests/                      # Unit & API integration tests (pytest)
└── documentation/              # Architecture, licensing & hardware design notes
```

---

## Windows Setup Instructions

### Prerequisites
- **Windows 10/11** (tested on ASUS TUF F16, NVIDIA RTX 4050 6 GB VRAM, 16 GB RAM)
- **Python 3.12+**
- **Node.js 20+** and **npm 10+**

### 1. Python Virtual Environment & Dependencies

Run from the repository root (`D:\Try On\Try_ON-AI`):

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip

# Install PyTorch with CUDA 12.4 for RTX 4050 GPU acceleration (or CPU fallback if no GPU)
.\.venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124

# Install TRY ON backend, AI, and 3D packages
.\.venv\Scripts\python.exe -m pip install -r backend\requirements.txt
```

### 2. Environment Configuration

```powershell
Copy-Item .env.example .env
```

By default, `.env` stores caches (`HF_HOME`, `TORCH_HOME`, `ANNY_CACHE_DIR`) inside `./.cache/` on your workspace drive and uses SQLite (`./database/tryon.db`) for zero-config local development. To use PostgreSQL, set `DATABASE_URL=postgresql+psycopg://user:password@localhost:5432/tryon`.

### 3. Download MediaPipe Task Models (Phase 2)

```powershell
New-Item -ItemType Directory -Force -Path ".cache\mediapipe" | Out-Null
Invoke-WebRequest -Uri "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task" -OutFile ".cache\mediapipe\pose_landmarker_lite.task"
Invoke-WebRequest -Uri "https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_segmenter/float16/latest/selfie_segmenter.tflite" -OutFile ".cache\mediapipe\selfie_segmenter.tflite"
```

### 4. Ingest & Index the Fashion Dataset (Phase 1)

If `datasets/recommendation/styles.csv` and `images/` are not present, the script downloads `paramaggarwal/fashion-product-images-small` (~565 MB, CC BY 4.0) via `kagglehub`, extracts CLIP + ResNet50 embeddings on GPU, and builds the FAISS indices:

```powershell
# Index 10,000 stratified items (fast) or pass --max-items 0 for all ~41,890 fashion items
.\.venv\Scripts\python.exe datasets\ingest_fashion.py --max-items 10000 --batch-size 128
```

### 5. Frontend Setup

```powershell
cd frontend
npm install
cd ..
```

---

## Running TRY ON

Open two terminals in the repository root:

**Terminal 1 — FastAPI Backend (`http://127.0.0.1:8000`):**
```powershell
.\.venv\Scripts\uvicorn.exe backend.main:app --host 127.0.0.1 --port 8000
```

**Terminal 2 — Next.js Frontend (`http://localhost:3000`):**
```powershell
cd frontend
npm run dev
```

Navigate to `http://localhost:3000`:
- **Home**, **Discover Fashion**, **AI Recommendations**, **My Avatar** (3D Avatar Studio + MGN Inspector), **My Wardrobe**, **My Profile**.

---

## Running Automated Tests

```powershell
.\.venv\Scripts\python.exe -m pytest -v
cd frontend
npx tsc --noEmit
npm run build
```

---

## Dataset & Model Licensing Notes

- **Kaggle Fashion Product Images (`fashion-product-images-small`):** CC BY 4.0.
- **Anny Parametric Body Model (`naver/anny`):** Apache 2.0 (commercially permissive). Generated avatars are parametric reconstructions fitted to multi-view silhouettes and landmarks, not raw 3D depth scans.
- **Multi-Garment Network (`Multi-Garmentdataset`, `Multi-Garmentdataset_02`):** Strictly **non-commercial research use only** (Max-Planck-Gesellschaft). Isolated in `datasets/mgn_inspector.py` for dataset inspection and kept decoupled from commercial avatar generation.
