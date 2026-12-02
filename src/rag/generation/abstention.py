"""
abstention.py — Retrieval-confidence abstention gate and IDF query-term coverage.

Evaluates a conjunction gate before LLM generation so clearly out-of-corpus queries
abstain immediately with zero Ollama calls while protecting symbol-heavy, table, and
explicit-label answerable queries from false refusals.
"""

from __future__ import annotations

import math
from typing import Any, Callable, Dict, List, Optional, Sequence, Set


def _parent_text(parent: Dict[str, Any]) -> str:
    """Extract readable text from either a parent record or a nested chunk dict."""
    if not isinstance(parent, dict):
        return ""
    text = parent.get("text")
    if text:
        return str(text)
    chunk = parent.get("chunk")
    if isinstance(chunk, dict):
        return str(chunk.get("text") or "")
    return ""


def compute_cov_idf(
    query: str,
    parents: Sequence[Dict[str, Any]],
    df: Optional[Dict[str, int]] = None,
    num_docs: Optional[int] = None,
    top_n: Optional[int] = 5,
    tokenizer: Optional[Callable[[str], List[str]]] = None,
    allow_math_symbols: bool = False,
) -> float:
    """
    Compute IDF-weighted fraction of unique query tokens covered by the top parents.

    Returns 1.0 when the query yields no indexable tokens (e.g., pure symbol queries)
    so the abstention gate never false-refuses on empty BM25 tokenizations.
    """
    if tokenizer is None:
        from src.rag.retrieval.hybrid import tokenize_bm25

        def _tok(text: str) -> List[str]:
            return tokenize_bm25(text, allow_math_symbols=allow_math_symbols)

        tokenize_fn = _tok
    else:
        tokenize_fn = tokenizer

    q_tokens = list(dict.fromkeys(tokenize_fn(query or "")))
    if not q_tokens:
        return 1.0

    target_parents = parents[:top_n] if top_n is not None else parents
    doc_tokens: Set[str] = set()
    for parent in target_parents:
        p_text = _parent_text(parent)
        if p_text:
            doc_tokens.update(tokenize_fn(p_text))

    use_idf = df is not None and num_docs is not None and num_docs > 0
    total_idf = 0.0
    matched_idf = 0.0
    for tok in q_tokens:
        if use_idf:
            df_t = min(max(0, int(df.get(tok, 0))), num_docs)  # type: ignore[union-attr]
            weight = math.log(1.0 + (num_docs - df_t + 0.5) / (df_t + 0.5))  # type: ignore[operator]
        else:
            weight = 1.0
        total_idf += weight
        if tok in doc_tokens:
            matched_idf += weight

    if total_idf <= 0.0:
        return 1.0
    return float(matched_idf / total_idf)


def attach_retrieval_confidence(
    parents: List[Dict[str, Any]],
    *,
    query: str,
    max_ce: Optional[float] = None,
    top1_dense: Optional[float] = None,
    top1_bm25: Optional[float] = None,
    top1_rrf: Optional[float] = None,
    has_labels: bool = False,
    reranked: bool = False,
    df: Optional[Dict[str, int]] = None,
    num_docs: Optional[int] = None,
    allow_math_symbols: bool = False,
    cov_idf_top5: Optional[float] = None,
) -> float:
    """Compute cov_idf_top5 if needed and attach retrieval_confidence to each parent."""
    cov_val = (
        float(cov_idf_top5)
        if cov_idf_top5 is not None
        else compute_cov_idf(
            query,
            parents[:5],
            df=df,
            num_docs=num_docs,
            allow_math_symbols=allow_math_symbols,
        )
    )
    confidence = {
        "max_ce": float(max_ce) if max_ce is not None else None,
        "top1_dense": float(top1_dense) if top1_dense is not None else None,
        "top1_bm25": float(top1_bm25) if top1_bm25 is not None else None,
        "top1_rrf": float(top1_rrf) if top1_rrf is not None else None,
        "cov_idf_top5": cov_val,
        "has_labels": bool(has_labels),
        "reranked": bool(reranked),
    }
    for parent in parents:
        parent["retrieval_confidence"] = dict(confidence)
    return cov_val


def evaluate_abstention_gate(
    question: str,
    retrieved_results: List[Dict[str, Any]],
    config: Optional[Any] = None,
) -> Dict[str, Any]:
    """
    Evaluate whether retrieval confidence is too low to attempt LLM generation.

    The gate activates only when ABSTENTION_GATE_ENABLED is truthy and either
    retrieval returned no results or retrieved_results[0] carries retrieval_confidence.
    """
    if config is None:
        raw: Dict[str, Any] = {}
    elif hasattr(config, "raw"):
        raw = config.raw
    else:
        raw = dict(config)

    enabled = bool(raw.get("ABSTENTION_GATE_ENABLED", False))
    first = retrieved_results[0] if retrieved_results else None
    raw_conf = first.get("retrieval_confidence") if isinstance(first, dict) else None

    if not enabled:
        return {
            "abstain": False,
            "reason": "gate_disabled",
            "signals": dict(raw_conf) if isinstance(raw_conf, dict) else {},
        }

    if not retrieved_results:
        return {
            "abstain": True,
            "reason": "empty_retrieval",
            "signals": {"retrieved_count": 0},
        }

    if not isinstance(raw_conf, dict):
        return {
            "abstain": False,
            "reason": "missing_retrieval_confidence",
            "signals": {},
        }

    has_labels = bool(raw_conf.get("has_labels", False))
    max_ce = float(raw_conf["max_ce"]) if raw_conf.get("max_ce") is not None else None
    top1_dense = float(raw_conf["top1_dense"]) if raw_conf.get("top1_dense") is not None else None
    top1_bm25 = float(raw_conf["top1_bm25"]) if raw_conf.get("top1_bm25") is not None else None
    top1_rrf = float(raw_conf["top1_rrf"]) if raw_conf.get("top1_rrf") is not None else None
    cov_idf_top5 = (
        float(raw_conf["cov_idf_top5"])
        if raw_conf.get("cov_idf_top5") is not None
        else compute_cov_idf(question, retrieved_results[:5])
    )

    signals: Dict[str, Any] = {
        "max_ce": max_ce,
        "top1_dense": top1_dense,
        "top1_bm25": top1_bm25,
        "top1_rrf": top1_rrf,
        "cov_idf_top5": cov_idf_top5,
        "has_labels": has_labels,
        "reranked": bool(raw_conf.get("reranked", False)),
    }

    ce_threshold = float(raw.get("ABSTENTION_CE_MAX_THRESHOLD", -3.5))
    cov_threshold = float(raw.get("ABSTENTION_COV_IDF_THRESHOLD", 0.45))
    dense_threshold = float(raw.get("ABSTENTION_DENSE_THRESHOLD", 0.675))
    skip_when_label_match = bool(raw.get("ABSTENTION_SKIP_WHEN_LABEL_MATCH", True))

    if has_labels and skip_when_label_match:
        return {
            "abstain": False,
            "reason": "explicit_label_match",
            "signals": signals,
        }

    if max_ce is not None:
        if max_ce < ce_threshold and cov_idf_top5 < cov_threshold:
            return {
                "abstain": True,
                "reason": "low_ce_and_low_cov_idf",
                "signals": signals,
            }
        return {
            "abstain": False,
            "reason": "passed_ce_gate",
            "signals": signals,
        }

    if top1_dense is None:
        return {
            "abstain": False,
            "reason": "missing_dense_and_ce_signals",
            "signals": signals,
        }

    if top1_dense < dense_threshold and cov_idf_top5 < cov_threshold:
        return {
            "abstain": True,
            "reason": "low_dense_and_low_cov_idf",
            "signals": signals,
        }

    return {
        "abstain": False,
        "reason": "passed_dense_gate",
        "signals": signals,
    }
