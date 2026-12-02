"""
model.py — Embedding model factory and process-wide cache for BGE-small-en-v1.5.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple
from langchain_huggingface import HuggingFaceEmbeddings

_DEFAULT_MODEL = "BAAI/bge-small-en-v1.5"
_DEFAULT_QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "

_EMBEDDINGS_CACHE: Dict[Tuple[str, str, bool, bool, int, str], HuggingFaceEmbeddings] = {}


def clear_embeddings_cache() -> None:
    """Clear all cached HuggingFaceEmbeddings instances."""
    _EMBEDDINGS_CACHE.clear()


def get_embeddings(config: Optional[Dict[str, Any] | Any] = None) -> HuggingFaceEmbeddings:
    """Instantiate (or reuse cached) normalized BGE embedding model."""
    cfg = config.raw if (config and hasattr(config, "raw")) else (config or {})
    model_name = str(cfg.get("EMBEDDING_MODEL", _DEFAULT_MODEL) or _DEFAULT_MODEL)
    raw_instruction = cfg.get("QUERY_INSTRUCTION", _DEFAULT_QUERY_INSTRUCTION)
    instruction = str(raw_instruction) if raw_instruction else ""
    query_only = bool(cfg.get("QUERY_INSTRUCTION_ONLY_FOR_QUERIES", False))
    raw_norm = cfg.get("EMBED_NORMALIZE", True)
    normalize_embeddings = True if raw_norm is None else bool(raw_norm)
    raw_batch = cfg.get("EMBED_BATCH_SIZE", 8)
    batch_size = max(1, int(8 if raw_batch is None else raw_batch))
    device = str(cfg.get("EMBED_DEVICE", "cpu") or "cpu")

    cache_key = (
        model_name,
        instruction,
        query_only,
        normalize_embeddings,
        batch_size,
        device,
    )
    cached = _EMBEDDINGS_CACHE.get(cache_key)
    if cached is not None:
        return cached

    encode_kwargs: Dict[str, Any] = {
        "normalize_embeddings": normalize_embeddings,
        "batch_size": batch_size,
    }
    query_encode_kwargs: Dict[str, Any] = {
        "normalize_embeddings": normalize_embeddings,
        "batch_size": batch_size,
    }
    if instruction:
        query_encode_kwargs["prompt"] = instruction
        if not query_only:
            encode_kwargs["prompt"] = instruction

    emb = HuggingFaceEmbeddings(
        model_name=model_name,
        model_kwargs={"device": device},
        encode_kwargs=encode_kwargs,
        query_encode_kwargs=query_encode_kwargs,
    )
    _EMBEDDINGS_CACHE[cache_key] = emb
    return emb
