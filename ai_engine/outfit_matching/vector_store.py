"""FAISS vector store with cosine similarity and metadata filtering."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

try:
    import faiss  # type: ignore
except Exception as exc:  # pragma: no cover - Windows DLL fallback
    faiss = None  # type: ignore
    _FAISS_IMPORT_ERR = exc
else:
    _FAISS_IMPORT_ERR = None

from ai_engine.feature_extraction.extractors import l2_normalize

logger = logging.getLogger(__name__)


class FashionVectorIndex:
    """Manages FAISS inner-product (cosine) indices with exact NumPy mmap fallback."""

    def __init__(self, index_dir: Path) -> None:
        self.index_dir = Path(index_dir)
        self.index_dir.mkdir(parents=True, exist_ok=True)
        self.clip_index: Optional[Any] = None
        self.resnet_index: Optional[Any] = None
        self.product_ids: List[int] = []
        self.clip_embeddings: Optional[np.ndarray] = None
        self.resnet_embeddings: Optional[np.ndarray] = None

    @property
    def clip_path(self) -> Path:
        return self.index_dir / "clip.faiss"

    @property
    def resnet_path(self) -> Path:
        return self.index_dir / "resnet.faiss"

    @property
    def mapping_path(self) -> Path:
        return self.index_dir / "product_ids.json"

    @property
    def clip_npy_path(self) -> Path:
        return self.index_dir / "clip_embeddings.npy"

    @property
    def resnet_npy_path(self) -> Path:
        return self.index_dir / "resnet_embeddings.npy"

    def is_ready(self) -> bool:
        return self.mapping_path.exists() and (
            self.clip_path.exists()
            or self.resnet_path.exists()
            or self.clip_npy_path.exists()
            or self.resnet_npy_path.exists()
        )

    def build_and_save(
        self,
        product_ids: Sequence[int],
        clip_embeddings: Optional[np.ndarray] = None,
        resnet_embeddings: Optional[np.ndarray] = None,
    ) -> None:
        """Build FAISS IndexFlatIP indices (plus .npy fallback) from L2-normalized embeddings."""
        if not product_ids:
            raise ValueError("Cannot build vector index with zero products.")
        self.product_ids = [int(pid) for pid in product_ids]

        if clip_embeddings is not None and len(clip_embeddings) > 0:
            normed = l2_normalize(clip_embeddings)
            np.save(self.clip_npy_path, normed)
            self.clip_embeddings = normed
            if faiss is not None:
                idx = faiss.IndexFlatIP(normed.shape[1])
                idx.add(normed)
                faiss.write_index(idx, str(self.clip_path))
                self.clip_index = idx
            else:
                logger.warning("FAISS unavailable (%s); saved NumPy clip matrix.", _FAISS_IMPORT_ERR)

        if resnet_embeddings is not None and len(resnet_embeddings) > 0:
            normed_r = l2_normalize(resnet_embeddings)
            np.save(self.resnet_npy_path, normed_r)
            self.resnet_embeddings = normed_r
            if faiss is not None:
                idx_r = faiss.IndexFlatIP(normed_r.shape[1])
                idx_r.add(normed_r)
                faiss.write_index(idx_r, str(self.resnet_path))
                self.resnet_index = idx_r

        self.mapping_path.write_text(json.dumps(self.product_ids), encoding="utf-8")
        logger.info("Saved vector index for %d products into %s", len(self.product_ids), self.index_dir)

    def load(self) -> bool:
        """Load persisted FAISS / NumPy indices from disk."""
        if not self.mapping_path.exists():
            return False
        self.product_ids = json.loads(self.mapping_path.read_text(encoding="utf-8"))
        if faiss is not None and self.clip_path.exists():
            self.clip_index = faiss.read_index(str(self.clip_path))
        if self.clip_npy_path.exists():
            self.clip_embeddings = np.load(self.clip_npy_path, mmap_mode="r")
        if faiss is not None and self.resnet_path.exists():
            self.resnet_index = faiss.read_index(str(self.resnet_path))
        if self.resnet_npy_path.exists():
            self.resnet_embeddings = np.load(self.resnet_npy_path, mmap_mode="r")
        return any(
            x is not None
            for x in (self.clip_index, self.resnet_index, self.clip_embeddings, self.resnet_embeddings)
        )

    @staticmethod
    def _search_backend(
        faiss_idx: Optional[Any],
        npy_matrix: Optional[np.ndarray],
        query: np.ndarray,
        k_fetch: int,
    ) -> Tuple[np.ndarray, np.ndarray]:
        q = l2_normalize(query).reshape(1, -1)
        if faiss_idx is not None:
            sims, idxs = faiss_idx.search(q, k_fetch)
            return sims[0], idxs[0]
        if npy_matrix is not None:
            sims_all = np.asarray(npy_matrix @ q.reshape(-1), dtype=np.float32)
            k = min(k_fetch, len(sims_all))
            top_idx = np.argpartition(-sims_all, k - 1)[:k] if k < len(sims_all) else np.arange(len(sims_all))
            top_idx = top_idx[np.argsort(-sims_all[top_idx])]
            return sims_all[top_idx], top_idx
        return np.array([], dtype=np.float32), np.array([], dtype=np.int64)

    def search_similar(
        self,
        clip_query: Optional[np.ndarray] = None,
        resnet_query: Optional[np.ndarray] = None,
        top_k: int = 20,
        oversample: int = 6,
        backend: str = "hybrid",
    ) -> List[Tuple[int, float]]:
        """Search vector index returning [(product_id, cosine_similarity), ...]."""
        if not self.product_ids:
            return []

        k_fetch = min(len(self.product_ids), max(top_k * oversample, top_k + 20))
        scores_by_pid: Dict[int, float] = {}

        has_clip = self.clip_index is not None or self.clip_embeddings is not None
        has_resnet = self.resnet_index is not None or self.resnet_embeddings is not None

        if backend in ("hybrid", "clip") and clip_query is not None and has_clip:
            sims, idxs = self._search_backend(self.clip_index, self.clip_embeddings, clip_query, k_fetch)
            weight = 0.7 if (backend == "hybrid" and resnet_query is not None and has_resnet) else 1.0
            for pos, sim in zip(idxs, sims):
                if pos < 0 or pos >= len(self.product_ids):
                    continue
                pid = self.product_ids[int(pos)]
                scores_by_pid[pid] = scores_by_pid.get(pid, 0.0) + weight * float(sim)

        if backend in ("hybrid", "resnet") and resnet_query is not None and has_resnet:
            sims_r, idxs_r = self._search_backend(self.resnet_index, self.resnet_embeddings, resnet_query, k_fetch)
            weight_r = 0.3 if (backend == "hybrid" and clip_query is not None and has_clip) else 1.0
            for pos, sim in zip(idxs_r, sims_r):
                if pos < 0 or pos >= len(self.product_ids):
                    continue
                pid = self.product_ids[int(pos)]
                scores_by_pid[pid] = scores_by_pid.get(pid, 0.0) + weight_r * float(sim)

        ranked = sorted(scores_by_pid.items(), key=lambda item: item[1], reverse=True)
        return ranked[:k_fetch]

    def get_clip_vector_by_embedding_index(self, embedding_index: int) -> Optional[np.ndarray]:
        if self.clip_embeddings is None:
            return None
        if 0 <= embedding_index < len(self.clip_embeddings):
            return np.array(self.clip_embeddings[embedding_index], dtype=np.float32)
        return None
