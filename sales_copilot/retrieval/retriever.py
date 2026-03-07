from __future__ import annotations

from typing import List

from sentence_transformers import CrossEncoder  # type: ignore

from sales_copilot.config import Settings
from sales_copilot.retrieval.metadata_filter import infer_call_type_from_query
from sales_copilot.storage.db import Database
from sales_copilot.storage.models import Segment
from sales_copilot.storage.vector_store import VectorStore
from sales_copilot.ingestion.embedder import get_default_embedder


class Retriever:
    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._db = Database(settings.db_path)
        self._vs = VectorStore(settings.faiss_index_path, settings.embedding_dim)
        self._embedder = get_default_embedder(settings)
        self._candidate_k = 15
        self._reranker_model = "cross-encoder/ms-marco-MiniLM-L-6-v2"
        self._cross_encoder: CrossEncoder | None = None
        self._cross_encoder_load_failed = False

    def _get_cross_encoder(self) -> CrossEncoder | None:
        if self._cross_encoder is not None:
            return self._cross_encoder
        if self._cross_encoder_load_failed:
            return None
        try:
            self._cross_encoder = CrossEncoder(self._reranker_model)
            return self._cross_encoder
        except Exception:
            self._cross_encoder_load_failed = True
            return None

    def retrieve(self, query: str, k: int = 5) -> List[Segment]:
        # Metadata-based routing is minimal in this take-home version; we could
        # filter calls by call_type before searching vectors if we also index
        # per-call embeddings. For simplicity we only influence future routing.
        _ = infer_call_type_from_query(query)

        embedding = self._embedder.embed([query])[0]
        results = self._vs.search(embedding, k=max(self._candidate_k, k))
        embedding_ids = [eid for eid, _score in results]
        segment_ids = self._db.get_segment_ids_for_embedding_ids(embedding_ids)
        segments = self._db.get_segments_by_ids(segment_ids)
        segment_by_id = {seg.id: seg for seg in segments if seg.id is not None}
        ordered_segments = [segment_by_id[sid] for sid in segment_ids if sid in segment_by_id]
        if not ordered_segments:
            return []

        # Step 2: rerank top candidates with CrossEncoder.
        cross_encoder = self._get_cross_encoder()
        if cross_encoder is None:
            # Fallback to FAISS-ranked results if reranker model is unavailable.
            fallback = ordered_segments[:k]
            for i, seg in enumerate(fallback):
                setattr(seg, "rerank_score", float(results[i][1]))
            return fallback

        pairs = [(query, seg.text) for seg in ordered_segments]
        scores = cross_encoder.predict(pairs)
        scored = []
        for seg, score in zip(ordered_segments, scores):
            seg_score = float(score)
            setattr(seg, "rerank_score", seg_score)
            scored.append((seg, seg_score))

        scored.sort(key=lambda item: item[1], reverse=True)
        return [seg for seg, _score in scored[:k]]
