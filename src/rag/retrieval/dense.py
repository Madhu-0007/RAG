"""
dense.py — Production retriever entrypoint with dense and config-driven hybrid routing.

Note: Callers importing `DenseRetriever` (including `main.py` and the frozen `eval_rag.py`)
stay aligned with `RAGPipeline` when `RETRIEVAL_MODE` in `config.yaml` is set to `"hybrid"`.
Pass `mode="dense"` to force pure dense vector search explicitly.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.rag.chunking.parent_child import expand_to_parents
from src.rag.config import Config, load_config
from src.rag.embeddings.model import get_embeddings
from src.rag.indexing.vector_store import VectorStore


class DenseRetriever:
    """
    Production Retriever supporting pure dense similarity search and config-selected
    hybrid BM25 + dense RRF mode (`RETRIEVAL_MODE`).
    """

    def __init__(
        self,
        config: Optional[Config | Dict[str, Any]] = None,
        chroma_path: Optional[Path | str] = None,
        collection_name: Optional[str] = None,
        embeddings: Optional[Any] = None,
        mode: Optional[str] = None,
    ):
        self.cfg = config or load_config()
        raw = self.cfg.raw if hasattr(self.cfg, "raw") else self.cfg
        self.mode = mode or raw.get("RETRIEVAL_MODE", "dense")
        self.k = int(raw.get("TOP_K", 5))

        self._chroma_path = Path(chroma_path) if chroma_path else Path(raw["PATHS"]["chroma"])
        self._collection_name = collection_name or raw.get("CHROMA_COLLECTION", "textbooks")

        chunks_path = Path(raw["PATHS"]["chunks"])
        parents_path = Path(raw["PATHS"]["parents"])

        self.chunks: List[Dict[str, Any]] = []
        if chunks_path.exists():
            with open(chunks_path, "r", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        self.chunks.append(json.loads(line))
        self.chunk_map = {c["chunk_id"]: c for c in self.chunks}

        self.parents: Dict[str, Dict[str, Any]] = {}
        if parents_path.exists():
            with open(parents_path, "r", encoding="utf-8") as f:
                p_list = json.load(f)
                self.parents = {p["parent_id"]: p for p in p_list}

        self.embeddings = embeddings or get_embeddings(self.cfg)
        self.vector_store = VectorStore(self._chroma_path, self.embeddings, collection_name=self._collection_name)

        self._hybrid: Optional[Any] = None
        if self.mode == "hybrid":
            from src.rag.retrieval.hybrid import HybridRetriever
            self._hybrid = HybridRetriever(
                config=self.cfg,
                chroma_path=self._chroma_path,
                collection_name=self._collection_name,
                embeddings=self.embeddings,
                chunks=self.chunks,
                chunk_map=self.chunk_map,
                parents=self.parents,
                vector_store=self.vector_store,
            )

    def _use_hybrid(self, mode_override: Optional[str]) -> bool:
        active = mode_override or self.mode
        if active == "hybrid" and self._hybrid is None:
            from src.rag.retrieval.hybrid import HybridRetriever
            self._hybrid = HybridRetriever(
                config=self.cfg,
                chroma_path=self._chroma_path,
                collection_name=self._collection_name,
                embeddings=self.embeddings,
                chunks=self.chunks,
                chunk_map=self.chunk_map,
                parents=self.parents,
                vector_store=self.vector_store,
            )
        return active == "hybrid"

    def retrieve_candidates(
        self,
        query: str,
        n: int = 20,
        filters: Optional[Dict[str, Any]] = None,
        mode: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Retrieve top-N candidate child chunks before parent expansion."""
        if self._use_hybrid(mode):
            return self._hybrid.retrieve_candidates(query, n=n, filters=filters)

        raw_results = self.vector_store.similarity_search_with_score(query, k=n, filter=filters)
        candidates = []
        for rank, (doc, dist) in enumerate(raw_results, start=1):
            cid = doc.metadata.get("chunk_id")
            chunk = self.chunk_map.get(cid)
            sim = 1.0 / (1.0 + dist)
            if chunk:
                c = dict(chunk)
                c["score"] = sim
                c["rank"] = rank
                candidates.append(c)
            elif cid:
                c = {
                    "chunk_id": cid,
                    "text": doc.page_content,
                    "metadata": doc.metadata,
                    "score": sim,
                    "rank": rank,
                    **doc.metadata,
                }
                candidates.append(c)
        return candidates

    def retrieve(
        self,
        query: str,
        k: Optional[int] = None,
        chapter_no: Optional[int] = None,
        page_no: Optional[int] = None,
        candidate_pool_size: Optional[int] = None,
        mode: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Execute similarity retrieval (dense or config-driven hybrid) with parent expansion."""
        if self._use_hybrid(mode):
            return self._hybrid.retrieve(
                query,
                k=k,
                chapter_no=chapter_no,
                page_no=page_no,
                candidate_pool_size=candidate_pool_size,
                mode=mode,
            )

        raw = self.cfg.raw if hasattr(self.cfg, "raw") else self.cfg
        final_k = k if k is not None else self.k
        pool_size = candidate_pool_size or raw.get("CANDIDATE_POOL_SIZE", 20)
        max_words = raw.get("MAX_CONTEXT_WORDS", 3600)

        conds: List[Dict[str, Any]] = []
        if chapter_no is not None:
            conds.append({"chapter_no": chapter_no})
        if page_no is not None:
            conds.append({"min_page_no": {"$lte": page_no}})
            conds.append({"max_page_no": {"$gte": page_no}})

        query_filters: Optional[Dict[str, Any]] = None
        if len(conds) == 1:
            query_filters = conds[0]
        elif len(conds) > 1:
            query_filters = {"$and": conds}

        candidates = self.retrieve_candidates(query, n=pool_size, filters=query_filters, mode="dense")
        top1_dense = float(candidates[0]["score"]) if candidates and "score" in candidates[0] else None

        parents = expand_to_parents(
            candidates,
            self.parents,
            max_parents=final_k,
            max_words=max_words,
        )

        from src.rag.generation.abstention import attach_retrieval_confidence

        df = getattr(self._hybrid, "_bm25_df", None) if self._hybrid is not None else None
        num_docs = getattr(self._hybrid, "_bm25_num_docs", None) if self._hybrid is not None else None
        allow_math = bool(raw.get("BM25_ALLOW_MATH_SYMBOLS", False))

        attach_retrieval_confidence(
            parents,
            query=query,
            max_ce=None,
            top1_dense=top1_dense,
            top1_bm25=None,
            top1_rrf=None,
            has_labels=False,
            reranked=False,
            df=df,
            num_docs=num_docs,
            allow_math_symbols=allow_math,
        )

        return parents
