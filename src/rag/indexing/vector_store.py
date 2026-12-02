"""
vector_store.py — ChromaDB persistence, collection management, and indexing.
"""

import gc
import json
import logging
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from langchain_chroma import Chroma

logger = logging.getLogger(__name__)

VALID_INSTRUCTION_MODES = ("query_only", "uniform")


def detect_instruction_mode(embeddings: Any) -> Optional[str]:
    """Infer 'query_only' or 'uniform' instruction mode from embeddings kwargs, or None if unknown."""
    if embeddings is None:
        return None
    enc = getattr(embeddings, "encode_kwargs", None)
    q_enc = getattr(embeddings, "query_encode_kwargs", None)
    if not isinstance(enc, dict) and not isinstance(q_enc, dict):
        return None

    enc_dict = enc if isinstance(enc, dict) else {}
    q_enc_dict = q_enc if isinstance(q_enc, dict) else {}
    doc_has_prompt = bool(enc_dict.get("prompt"))
    query_has_prompt = bool(q_enc_dict.get("prompt"))

    if query_has_prompt and not doc_has_prompt:
        return "query_only"
    if doc_has_prompt:
        return "uniform"
    if isinstance(enc, dict) and isinstance(q_enc, dict):
        return "uniform"
    return None


def _opt_int(val: Any, default: int = -1) -> int:
    return default if val is None else int(val)


def _opt_str(val: Any, default: str = "") -> str:
    return default if val is None else str(val)


class VectorStore:
    def __init__(self, chroma_path: Path | str, embeddings: Any, collection_name: str = "textbooks"):
        self.chroma_path = Path(chroma_path)
        self.embeddings = embeddings
        self.collection_name = collection_name
        self._store = Chroma(
            collection_name=self.collection_name,
            embedding_function=self.embeddings,
            persist_directory=str(self.chroma_path),
        )
        self._warn_on_instruction_mode_mismatch()

    def _warn_on_instruction_mode_mismatch(self) -> None:
        """Emit a non-fatal warning when persisted collection mode mismatches runtime embeddings."""
        try:
            col = getattr(self._store, "_collection", None)
            if col is None:
                return
            meta = getattr(col, "metadata", None)
            if not isinstance(meta, dict):
                meta = {}
            stored_mode = meta.get("instruction_mode")
            if stored_mode is None:
                col_count = col.count() if hasattr(col, "count") else 0
                has_legacy_meta = "embedding_model" in meta
                if has_legacy_meta or (isinstance(col_count, int) and col_count > 0):
                    stored_mode = "uniform"
                else:
                    return
            runtime_mode = detect_instruction_mode(self.embeddings)
            if runtime_mode is not None and stored_mode != runtime_mode:
                msg = (
                    f"Chroma collection '{self.collection_name}' at '{self.chroma_path}' has "
                    f"instruction_mode='{stored_mode}', but runtime embeddings use '{runtime_mode}'. "
                    "Dense similarity scores may be misaligned."
                )
                logger.warning(msg)
                warnings.warn(msg, UserWarning, stacklevel=3)
        except Exception as exc:
            logger.debug("Skipping instruction_mode compatibility check: %s", exc)

    @property
    def store(self) -> Chroma:
        return self._store

    @property
    def collection_metadata(self) -> Dict[str, Any]:
        col = getattr(self._store, "_collection", None)
        meta = getattr(col, "metadata", None)
        return dict(meta) if isinstance(meta, dict) else {}

    def similarity_search_with_score(self, query: str, k: int = 5, filter: Optional[Dict[str, Any]] = None) -> List[Tuple[Any, float]]:
        if query is None or k is None or k <= 0:
            return []
        total = self.count()
        if isinstance(total, int):
            if total <= 0:
                return []
            k = min(k, total)
        return self._store.similarity_search_with_score(query, k=k, filter=filter)

    def similarity_search_by_vector(self, embedding: List[float], k: int = 5, filter: Optional[Dict[str, Any]] = None) -> List[Tuple[Any, float]]:
        if embedding is None or len(embedding) == 0 or k is None or k <= 0:
            return []
        total = self.count()
        if isinstance(total, int):
            if total <= 0:
                return []
            k = min(k, total)
        return self._store.similarity_search_by_vector(embedding, k=k, filter=filter)

    def count(self) -> int:
        return self._store._collection.count()


def rebuild_chroma(
    chunks: List[Dict[str, Any]],
    embeddings: Any,
    chroma_path: Path | str,
    model_name: Optional[str],
    collection_name: str = "textbooks",
    instruction_mode: Optional[str] = None,
    batch_size: int = 32,
) -> Chroma:
    """Rebuild ChromaDB collection from scratch in batches."""
    import chromadb

    if instruction_mode is not None and instruction_mode not in VALID_INSTRUCTION_MODES:
        raise ValueError(
            f"Invalid instruction_mode={instruction_mode!r}; expected one of {VALID_INSTRUCTION_MODES}"
        )
    resolved_mode = instruction_mode or detect_instruction_mode(embeddings) or "uniform"
    resolved_model = _opt_str(model_name or getattr(embeddings, "model_name", None), "unknown") or "unknown"

    chroma_path = Path(chroma_path)
    chroma_path.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(chroma_path))
    try:
        client.delete_collection(collection_name)
    except Exception:
        pass

    store = Chroma(
        client=client,
        collection_name=collection_name,
        embedding_function=embeddings,
        collection_metadata={
            "embedding_model": resolved_model,
            "embedding_dim": 384,
            "instruction_mode": resolved_mode,
        },
    )

    embeddable = [c for c in (chunks or []) if not c.get("embed_exclude", False)]
    docs = []
    metas = []
    ids = []

    for c in embeddable:
        h = c.get("headings") or c.get("section_path") or ""
        h_str = " > ".join(str(item) for item in h) if isinstance(h, list) else _opt_str(h)

        min_page = c.get("min_page_no")
        if min_page is None:
            min_page = c.get("page_start")
        max_page = c.get("max_page_no")
        if max_page is None:
            max_page = c.get("page_end")
        min_pdf = c.get("min_pdf_idx")
        if min_pdf is None:
            min_pdf = c.get("pdf_page_start")
        max_pdf = c.get("max_pdf_idx")
        if max_pdf is None:
            max_pdf = c.get("pdf_page_end")

        slug = _opt_str(c.get("slug") or c.get("book"))
        meta: Dict[str, Any] = {
            "chunk_id": _opt_str(c["chunk_id"]),
            "parent_id": _opt_str(c.get("parent_id")),
            "slug": slug,
            "book": slug,
            "chunk_type": _opt_str(c.get("chunk_type"), "text") or "text",
            "chapter_no": _opt_int(c.get("chapter_no"), -1),
            "min_page_no": _opt_int(min_page, -1),
            "max_page_no": _opt_int(max_page, -1),
            "min_pdf_idx": _opt_int(min_pdf, -1),
            "max_pdf_idx": _opt_int(max_pdf, -1),
            "section_title": _opt_str(c.get("section_title")),
            "headings": h_str,
            "word_count": _opt_int(c.get("word_count"), 0),
        }
        if c.get("figure_info"):
            fi = c["figure_info"]
            meta["figure_caption"] = _opt_str(fi.get("caption"))
            meta["figure_label"] = _opt_str(fi.get("label"))
            meta["figure_image_path"] = _opt_str(fi.get("image_path"))
        elif c.get("label") and meta["chunk_type"] == "figure":
            meta["figure_label"] = _opt_str(c.get("label"))
            meta["figure_caption"] = _opt_str(c.get("figure_caption"))
            meta["figure_image_path"] = _opt_str(c.get("image_path"))

        if c.get("table_info"):
            ti = c["table_info"]
            meta["table_caption"] = _opt_str(ti.get("caption"))
            meta["table_summary"] = _opt_str(ti.get("summary"))
            meta["table_index"] = _opt_int(ti.get("table_index"), -1)
            meta["slice_index"] = _opt_int(ti.get("slice_index"), -1)
        elif c.get("label") and meta["chunk_type"] == "table":
            meta["table_caption"] = _opt_str(c.get("table_caption"))
            meta["table_summary"] = _opt_str(c.get("summary"))

        if c.get("formula_info"):
            foi = c["formula_info"]
            meta["formula_id"] = _opt_str(foi.get("formula_id"))
            meta["equation_number"] = _opt_str(foi.get("equation_number"))
            meta["formula_caption"] = _opt_str(foi.get("formula_caption"))
            meta["formula_image_path"] = _opt_str(foi.get("image_path"))
            meta["formula_lines"] = json.dumps(foi.get("formula_lines") or [])
            meta["text_confidence"] = _opt_str(foi.get("text_confidence"), "low") or "low"
        elif c.get("equation_no"):
            meta["equation_number"] = _opt_str(c.get("equation_no"))
            meta["formula_caption"] = _opt_str(c.get("formula_caption"))
            meta["formula_image_path"] = _opt_str(c.get("image_path"))

        docs.append(_opt_str(c.get("text")))
        metas.append({k: v for k, v in meta.items() if v is not None})
        ids.append(_opt_str(c["chunk_id"]))

    step = max(1, int(batch_size))
    total = len(docs)
    for i in range(0, total, step):
        end = min(i + step, total)
        store.add_texts(
            texts=docs[i:end],
            metadatas=metas[i:end],
            ids=ids[i:end],
        )
        gc.collect()

    print(f"  Chroma collection '{collection_name}' indexed: {total} chunks stored at {chroma_path} (instruction_mode={resolved_mode})")
    return store
