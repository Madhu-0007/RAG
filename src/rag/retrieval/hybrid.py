"""
hybrid.py — BM25 + Dense Hybrid Retriever with Reciprocal Rank Fusion (RRF),
structured Figure/Table/Equation reference matching, and conditional parent-level
CrossEncoder reranking.
"""

from __future__ import annotations

import json
import math
import re
from collections import OrderedDict, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from rank_bm25 import BM25Okapi

from src.rag.chunking.parent_child import expand_to_parents
from src.rag.config import Config, load_config
from src.rag.embeddings.model import get_embeddings
from src.rag.indexing.vector_store import VectorStore

try:
    from src.rag.retrieval.decompose import decompose_query
except ImportError:
    decompose_query = None  # type: ignore[assignment]


_TOKEN_RE = re.compile(r"[a-zA-Z0-9]+(?:[.\-'][a-zA-Z0-9]+)*")
_MATH_TOKEN_RE = re.compile(r"[a-zA-Z0-9\u0370-\u03ff]+(?:[.\-'][a-zA-Z0-9\u0370-\u03ff]+)*")
_STOP = frozenset({
    "the", "a", "an", "in", "of", "to", "and", "or", "is", "it", "be",
    "that", "this", "are", "was", "were", "as", "at", "by", "for", "on", "with",
    "from", "not", "but", "if", "its", "can", "has", "have", "had", "been",
    "which", "their", "also", "than", "then", "so", "up", "do", "into",
    "about", "each", "some", "we", "they", "he", "she", "you", "i", "our",
    "will", "would", "could", "should", "may", "might", "must", "what",
    "how", "when", "where", "who", "why", "one", "two", "all", "any",
    "more", "such", "per",
})

_RERANKER_CACHE: Dict[Tuple[str, int], Any] = {}


def _get_cross_encoder(model_name: str, max_length: int = 512) -> Any:
    key = (model_name, max_length)
    if key not in _RERANKER_CACHE:
        from sentence_transformers import CrossEncoder
        _RERANKER_CACHE[key] = CrossEncoder(model_name, device="cpu", max_length=max_length)
    return _RERANKER_CACHE[key]


def _encode_no_special(tokenizer: Any, text: str) -> List[int]:
    """Encode text without special tokens, suppressing verbose length warnings when supported."""
    try:
        return list(tokenizer.encode(text, add_special_tokens=False, verbose=False))
    except TypeError:
        return list(tokenizer.encode(text, add_special_tokens=False))


def _locate_anchor_span(clean: str, clean_anchor: str) -> Optional[Tuple[int, int]]:
    """Locate child anchor text span (start, end) inside cleaned parent text."""
    if not clean or not clean_anchor:
        return None
    pos = clean.find(clean_anchor)
    if pos != -1:
        return pos, pos + len(clean_anchor)

    clean_low = clean.lower()
    anchor_low = clean_anchor.lower()
    pos = clean_low.find(anchor_low)
    if pos != -1:
        return pos, pos + len(clean_anchor)

    # Probe distinctive start/middle/end slices in case of boundary clipping
    anchor_len = len(anchor_low)
    probe_len = min(100, anchor_len)
    while probe_len >= 24:
        offsets = [0]
        if anchor_len > probe_len:
            offsets.append(max(0, (anchor_len - probe_len) // 2))
            offsets.append(anchor_len - probe_len)
        for off in offsets:
            probe = anchor_low[off : off + probe_len]
            hit = clean_low.find(probe)
            if hit != -1:
                start = max(0, hit - off)
                end = min(len(clean), start + anchor_len)
                return start, end
        probe_len //= 2
    return None


def _build_anchor_window(
    query: str,
    clean: str,
    anchor_text: str,
    window_chars: int,
    char_wins: List[str],
) -> Optional[str]:
    """Build a window centered around the matched child anchor inside parent text."""
    clean_anchor = _clean_for_reranker(anchor_text)
    if not clean_anchor:
        return None

    span = _locate_anchor_span(clean, clean_anchor)
    if span is not None:
        match_start, match_end = span
        if match_end - match_start <= window_chars:
            center = (match_start + match_end) // 2
        else:
            # Anchor exceeds window_chars: center on earliest query token hit inside child span
            span_low = clean[match_start:match_end].lower()
            focus = (match_start + match_end) // 2
            best_pos: Optional[int] = None
            for tok in tokenize_bm25(query):
                idx = span_low.find(tok)
                if idx != -1 and (best_pos is None or idx < best_pos):
                    best_pos = idx
            if best_pos is not None:
                focus = match_start + best_pos
            center = focus
        win_start = max(0, min(len(clean) - window_chars, center - window_chars // 2))
        return clean[win_start : win_start + window_chars]

    # Fallback: pick sliding window with highest lexical overlap with anchor_text
    anchor_toks = set(tokenize_bm25(clean_anchor))
    if not anchor_toks or not char_wins:
        return None
    best_win: Optional[str] = None
    best_overlap = 0
    for win in char_wins:
        overlap = len(anchor_toks.intersection(tokenize_bm25(win)))
        if overlap > best_overlap:
            best_overlap = overlap
            best_win = win
    return best_win


def _split_reranker_windows(
    query: str,
    text: str,
    tokenizer: Any = None,
    window_chars: int = 1200,
    stride: int = 600,
    max_tokens: int = 512,
    anchor_text: Optional[str] = None,
    max_windows: Optional[int] = None,
    query_token_ids: Optional[List[int]] = None,
) -> List[str]:
    """Split cleaned parent text into overlapping windows <= max_tokens, prioritizing child anchor."""
    clean = _clean_for_reranker(text)
    if not clean:
        return [""]

    stride = max(1, stride)
    if len(clean) <= window_chars:
        char_wins = [clean]
    else:
        char_wins = []
        for pos in range(0, len(clean), stride):
            win = clean[pos : pos + window_chars]
            char_wins.append(win)
            if pos + window_chars >= len(clean):
                break

        if anchor_text:
            clean_anchor = _clean_for_reranker(anchor_text)
            covered_count = len(char_wins[:max_windows]) if max_windows is not None else len(char_wins)
            covered_end = window_chars + max(0, covered_count - 1) * stride
            span = _locate_anchor_span(clean, clean_anchor) if clean_anchor else None
            beyond_coverage = span is None or span[1] > covered_end
            if beyond_coverage:
                anchor_win = _build_anchor_window(query, clean, anchor_text, window_chars, char_wins)
                if anchor_win:
                    ordered = [anchor_win]
                    seen_w = {anchor_win}
                    for w in char_wins:
                        if w not in seen_w:
                            seen_w.add(w)
                            ordered.append(w)
                    char_wins = ordered

    if tokenizer is None:
        return char_wins[:max_windows] if max_windows is not None else char_wins

    # Encode query once outside the window loop and slice doc tokens in one shot
    q_ids = (
        list(query_token_ids)
        if query_token_ids is not None
        else _encode_no_special(tokenizer, query)
    )
    special_margin = 16 if max_tokens > 32 else 4
    doc_budget = max(8, max_tokens - len(q_ids) - special_margin)
    tok_stride = max(16, doc_budget // 2)

    bounded: List[str] = []
    seen_bounded: Set[str] = set()
    for win in char_wins:
        w_ids = _encode_no_special(tokenizer, win)
        if len(w_ids) <= doc_budget:
            if win not in seen_bounded:
                seen_bounded.add(win)
                bounded.append(win)
        else:
            for pos in range(0, len(w_ids), tok_stride):
                sub_ids = w_ids[pos : pos + doc_budget]
                piece = tokenizer.decode(sub_ids, skip_special_tokens=True).strip()
                if piece and piece not in seen_bounded:
                    seen_bounded.add(piece)
                    bounded.append(piece)
                if max_windows is not None and len(bounded) >= max_windows:
                    break
                if pos + doc_budget >= len(w_ids):
                    break
        if max_windows is not None and len(bounded) >= max_windows:
            break

    if not bounded:
        fallback_ids = _encode_no_special(tokenizer, clean[:window_chars])[:doc_budget]
        fallback_txt = tokenizer.decode(fallback_ids, skip_special_tokens=True).strip()
        return [fallback_txt or clean[:window_chars]]
    return bounded[:max_windows] if max_windows is not None else bounded


def _clean_for_reranker(text: str) -> str:
    """Normalize markup and image links before CrossEncoder scoring."""
    t = re.sub(r"<!--.*?-->", " ", text, flags=re.S)
    t = re.sub(r"!\[[^\]]*\]\([^)]*\)", " ", t)
    t = re.sub(r"<br\s*/?>", " ", t, flags=re.I)
    t = re.sub(r"[|*_#]+", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def tokenize_bm25(text: str, allow_math_symbols: bool = False) -> List[str]:
    """Tokenize text while retaining dotted identifiers (2.2, 6.9), hyphenated terms, and optional 1-char/Greek symbols."""
    if allow_math_symbols:
        text = text.replace("\u03f5", "\u03b5")
        pattern = _MATH_TOKEN_RE
    else:
        pattern = _TOKEN_RE

    out: List[str] = []
    for raw_tok in pattern.findall(text):
        t = raw_tok.lower().strip(".-'")
        if not t or t in _STOP:
            continue
        if allow_math_symbols or len(t) > 1 or t.isdigit():
            out.append(t)
    return out


def _extract_explicit_refs(query: str) -> Tuple[Set[str], Set[str], Set[str]]:
    """Extract normalized figure, table, and equation numbers explicitly named in query."""
    figs = {m.group(1).lower() for m in re.finditer(r"\b(?:figure|fig\.?)\s+(\d+(?:\.\d+)?)\b", query, re.I)}
    tbls = {m.group(1).lower() for m in re.finditer(r"\b(?:table|tab\.?)\s+(\d+(?:\.\d+)?)\b", query, re.I)}
    eqs = {m.group(1).lower() for m in re.finditer(r"\b(?:equation|eq\.?)\s*\(?(\d+\.\d+)\)?", query, re.I)}
    return figs, tbls, eqs


_INCIDENTAL_MENTION_LEAD_RE = re.compile(
    r"(?:\(\s*$|\b(?:see|in|from|like|recall|compare|cf\.?|using|to|of|as\s+in|versus|vs\.?)\s+$)",
    re.IGNORECASE,
)
_EXERCISE_HDR_RE = re.compile(r"\*{0,2}\bExercise\s+\d+(?:\.\d+)*\b", re.IGNORECASE)
_LABEL_QUERY_FILLER = frozenset({
    "explain", "describe", "show", "shows", "showing", "illustrate", "illustrates",
    "depict", "depicts", "summarize", "state", "give", "tell", "say", "says",
    "mean", "means", "represent", "represents", "contents", "content", "caption",
    "diagram", "graph", "chart", "plot", "equation", "formula", "table", "figure",
    "fig", "eq", "tab", "number", "look", "like", "shown", "please", "briefly",
    "column", "columns", "row", "rows", "axis", "axes", "label", "labels",
    "panel", "panels", "curve", "curves",
})


def _is_incidental_example_mention(txt: str, match: re.Match, num: str) -> bool:
    """Return True if Example X.Y looks like an exercise/prose cross-reference rather than its definition."""
    ctx = txt[max(0, match.start() - 4) : match.end() + 4]
    is_bold_def = bool(re.search(rf"\*\*\s*Example\s+{re.escape(num)}\b", ctx, re.IGNORECASE))
    if is_bold_def:
        return False
    lead = txt[max(0, match.start() - 24) : match.start()]
    if _INCIDENTAL_MENTION_LEAD_RE.search(lead):
        return True
    if _EXERCISE_HDR_RE.search(txt[: match.start()]):
        return True
    return False


def _extract_narrative_refs(query: str) -> Tuple[Set[str], Set[str]]:
    """Extract explicit Example X.Y and Section X.Y numbers named in query."""
    examples = {m.group(1).lower() for m in re.finditer(r"\b(?:example|ex\.?)\s+(\d+\.\d+)\b", query, re.I)}
    sections: Set[str] = set()
    for m in re.finditer(r"\bsections?\s+(\d+\.\d+(?:\s*(?:,\s*(?:and|&)|,|and|&)\s*\d+\.\d+)*)", query, re.I):
        sections.update(re.findall(r"\d+\.\d+", m.group(1)))
    return examples, sections


class HybridRetriever:
    """
    BM25 + Dense retriever with RRF fusion, explicit label matching,
    and conditional parent-level CrossEncoder reranking.
    """

    def __init__(
        self,
        config: Optional[Config | Dict[str, Any]] = None,
        chroma_path: Optional[Path | str] = None,
        collection_name: Optional[str] = None,
        embeddings: Optional[Any] = None,
        bm25_weight: Optional[float] = None,
        dense_weight: Optional[float] = None,
        rrf_k: Optional[int] = None,
        label_boost: Optional[float] = None,
        chunks: Optional[List[Dict[str, Any]]] = None,
        chunk_map: Optional[Dict[str, Dict[str, Any]]] = None,
        parents: Optional[Dict[str, Dict[str, Any]]] = None,
        vector_store: Optional[Any] = None,
    ):
        self.cfg = config or load_config()
        raw = self.cfg.raw if hasattr(self.cfg, "raw") else self.cfg
        self.k = int(raw.get("TOP_K", 5))

        chunks_path = Path(raw["PATHS"]["chunks"])
        parents_path = Path(raw["PATHS"]["parents"])
        c_path = Path(chroma_path) if chroma_path else Path(raw["PATHS"]["chroma"])
        col_name = collection_name or raw.get("CHROMA_COLLECTION", "textbooks")

        self.bm25_weight = float(bm25_weight if bm25_weight is not None else raw.get("BM25_WEIGHT", 1.0))
        self.bm25_allow_math_symbols = bool(raw.get("BM25_ALLOW_MATH_SYMBOLS", False))
        self.dense_weight = float(dense_weight if dense_weight is not None else raw.get("DENSE_WEIGHT", 1.0))
        self.rrf_k = int(rrf_k if rrf_k is not None else raw.get("RRF_K", 60))
        self.label_boost = float(label_boost if label_boost is not None else raw.get("LABEL_MATCH_BOOST", 0.05))
        self.section_example_boost = float(raw.get("SECTION_EXAMPLE_BOOST", 0.03))

        self.reranker_enabled = bool(raw.get("RERANKER_ENABLED", False))
        self.reranker_model = str(raw.get("RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2"))
        self.reranker_weight = float(raw.get("RERANKER_WEIGHT", 0.5))
        self.reranker_ce_rrf_k = int(raw.get("RERANKER_CE_RRF_K", 60))
        self.rerank_top_parents = int(raw.get("RERANKER_TOP_PARENTS", 10))
        self.reranker_window_chars = int(raw.get("RERANKER_WINDOW_CHARS", 1600))
        self.reranker_window_stride = int(raw.get("RERANKER_WINDOW_STRIDE", 1200))
        self.reranker_max_windows = int(raw.get("RERANKER_MAX_WINDOWS_PER_PARENT", 2))
        self.reranker_window_top_candidates = int(raw.get("RERANKER_WINDOW_TOP_CANDIDATES", 5))
        self.reranker_max_length = int(raw.get("RERANKER_MAX_LENGTH", 512))
        self.reranker_include_tables = bool(raw.get("RERANKER_INCLUDE_TABLES", False))
        self.query_decomposition_enabled = bool(raw.get("QUERY_DECOMPOSITION_ENABLED", False))
        self.query_decomposition_max_subqueries = int(raw.get("QUERY_DECOMPOSITION_MAX_SUBQUERIES", 3))
        self.reranker = (
            _get_cross_encoder(self.reranker_model, self.reranker_max_length)
            if self.reranker_enabled
            else None
        )

        if chunks is not None:
            self.chunks = chunks
            self.chunk_map = chunk_map if chunk_map is not None else {c["chunk_id"]: c for c in self.chunks}
        else:
            self.chunks = []
            if chunks_path.exists():
                with open(chunks_path, "r", encoding="utf-8") as f:
                    for line in f:
                        if line.strip():
                            self.chunks.append(json.loads(line))
            self.chunk_map = {c["chunk_id"]: c for c in self.chunks}

        if parents is not None:
            self.parents = parents
        else:
            self.parents = {}
            if parents_path.exists():
                with open(parents_path, "r", encoding="utf-8") as f:
                    p_list = json.load(f)
                    self.parents = {p["parent_id"]: p for p in p_list}

        self.embeddings = embeddings or get_embeddings(self.cfg)
        if vector_store is not None:
            self.vector_store = vector_store
        else:
            self.vector_store = VectorStore(c_path, self.embeddings, collection_name=col_name)

        self.bm25_chunks = [c for c in self.chunks if not c.get("embed_exclude", False)]
        corpus_tokens = [
            tokenize_bm25(c["text"], allow_math_symbols=self.bm25_allow_math_symbols)
            for c in self.bm25_chunks
        ]
        self.bm25_index = BM25Okapi(corpus_tokens) if corpus_tokens else None

        # Precompute document-frequency table for IDF-weighted query coverage (Step 4)
        self._bm25_num_docs = len(corpus_tokens)
        self._bm25_df: Dict[str, int] = defaultdict(int)
        for doc_toks in corpus_tokens:
            for tok in set(doc_toks):
                self._bm25_df[tok] += 1
        self._query_stage_cache: OrderedDict[Any, Any] = OrderedDict()

    def clear_query_cache(self) -> None:
        """Clear the bounded per-instance query-stage cache."""
        cache = getattr(self, "_query_stage_cache", None)
        if cache is not None:
            cache.clear()

    def _cache_get(self, key: Any) -> Any:
        cache = getattr(self, "_query_stage_cache", None)
        if cache is None:
            return None
        val = cache.get(key)
        if val is not None:
            cache.move_to_end(key)
        return val

    def _cache_put(self, key: Any, value: Any, max_entries: int = 64) -> None:
        cache = getattr(self, "_query_stage_cache", None)
        if cache is None:
            cache = OrderedDict()
            self._query_stage_cache = cache
        cache[key] = value
        cache.move_to_end(key)
        while len(cache) > max_entries:
            cache.popitem(last=False)

    @staticmethod
    def _matches_filters(
        chunk: Dict[str, Any],
        chapter_no: Optional[int],
        page_no: Optional[int],
    ) -> bool:
        if chapter_no is not None and chunk.get("chapter_no") != chapter_no:
            return False
        if page_no is not None:
            p_min = chunk.get("min_page_no")
            if p_min is None:
                p_min = chunk.get("page_start")
            p_max = chunk.get("max_page_no")
            if p_max is None:
                p_max = chunk.get("page_end")
            if p_min is None or p_min > page_no:
                return False
            if p_max is not None and p_max < page_no:
                return False
        return True

    def _dense_candidates(
        self,
        query: str,
        n: int,
        filters: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        filters_key = json.dumps(filters, sort_keys=True, default=str) if filters else ""
        cache_key = (
            "dense",
            id(getattr(self, "vector_store", None)),
            len(getattr(self, "chunk_map", None) or {}),
            query,
            int(n),
            filters_key,
        )
        cached = self._cache_get(cache_key)
        if cached is not None:
            return [dict(c) for c in cached]

        raw_results = self.vector_store.similarity_search_with_score(query, k=n, filter=filters)
        candidates = []
        for rank, (doc, dist) in enumerate(raw_results, start=1):
            cid = doc.metadata.get("chunk_id")
            chunk = self.chunk_map.get(cid)
            sim = 1.0 / (1.0 + dist)
            if chunk:
                c = dict(chunk)
                c["score"] = sim
                c["dense_score"] = sim
                c["rank"] = rank
                candidates.append(c)
            elif cid:
                c = {
                    "chunk_id": cid,
                    "text": doc.page_content,
                    "metadata": doc.metadata,
                    "score": sim,
                    "dense_score": sim,
                    "rank": rank,
                    **doc.metadata,
                }
                candidates.append(c)
        self._cache_put(cache_key, [dict(c) for c in candidates])
        return candidates

    def _bm25_candidates(
        self,
        query: str,
        n: int,
        chapter_no: Optional[int] = None,
        page_no: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        if self.bm25_index is None:
            return []
        cache_key = (
            "bm25",
            id(self.bm25_index),
            bool(getattr(self, "bm25_allow_math_symbols", False)),
            len(getattr(self, "bm25_chunks", None) or []),
            query,
            int(n),
            chapter_no,
            page_no,
        )
        cached = self._cache_get(cache_key)
        if cached is not None:
            return [dict(c) for c in cached]

        q_tokens = tokenize_bm25(query, allow_math_symbols=self.bm25_allow_math_symbols)
        if not q_tokens:
            return []

        scores = self.bm25_index.get_scores(q_tokens)
        ranked = sorted(enumerate(scores), key=lambda x: -x[1])

        candidates = []
        for idx, score in ranked:
            if len(candidates) >= n:
                break
            if score <= 0:
                break
            chunk = self.bm25_chunks[idx]
            if not self._matches_filters(chunk, chapter_no, page_no):
                continue
            c = dict(chunk)
            c["score"] = float(score)
            c["bm25_score"] = float(score)
            c["rank"] = len(candidates) + 1
            candidates.append(c)
        self._cache_put(cache_key, [dict(c) for c in candidates])
        return candidates

    def _label_matches(
        self,
        query: str,
        chapter_no: Optional[int] = None,
        page_no: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        """Find chunks whose metadata/caption matches an explicit Figure/Table/Equation reference."""
        if self.label_boost <= 0:
            return []
        bm25_chunks = getattr(self, "bm25_chunks", None) or []
        cache_key = (
            "label",
            id(getattr(self, "bm25_chunks", None)),
            len(bm25_chunks),
            float(self.label_boost),
            query,
            chapter_no,
            page_no,
        )
        cached = self._cache_get(cache_key)
        if cached is not None:
            return list(cached)

        q_figs, q_tbls, q_eqs = _extract_explicit_refs(query)
        if not (q_figs or q_tbls or q_eqs):
            self._cache_put(cache_key, [])
            return []

        matched = []
        for chunk in bm25_chunks:
            if not self._matches_filters(chunk, chapter_no, page_no):
                continue
            hit = False
            ctype = chunk.get("chunk_type")
            if ctype == "figure" and q_figs:
                lbl = ((chunk.get("figure_info") or {}).get("label") or "").lower()
                if any(lbl == f"figure {num}" for num in q_figs):
                    hit = True
                elif any(re.search(rf"\b(?:Figure|Fig\.?)\s+{re.escape(num)}\b", chunk["text"], re.I) for num in q_figs):
                    hit = True
            elif ctype == "table" and q_tbls:
                cap = ((chunk.get("table_info") or {}).get("caption") or "").lower()
                if any(re.search(rf"\b(?:Table|Tab\.?)\s+{re.escape(num)}\b", cap or chunk["text"], re.I) for num in q_tbls):
                    hit = True
            elif ctype == "formula" and q_eqs:
                eq_no = str((chunk.get("formula_info") or {}).get("equation_number") or "").lower()
                if eq_no in q_eqs:
                    hit = True
            if hit:
                matched.append(chunk)
        self._cache_put(cache_key, list(matched))
        return matched

    def _narrative_label_matches(
        self,
        query: str,
        chapter_no: Optional[int] = None,
        page_no: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        """Find prose/formula chunks matching explicit Example X.Y or Section X.Y query references."""
        boost = float(getattr(self, "section_example_boost", 0.0) or 0.0)
        bm25_chunks = getattr(self, "bm25_chunks", None) or []
        if boost <= 0 or not bm25_chunks:
            return []
        cache_key = (
            "narr",
            id(bm25_chunks),
            len(bm25_chunks),
            boost,
            query,
            chapter_no,
            page_no,
        )
        cached = self._cache_get(cache_key)
        if cached is not None:
            return list(cached)

        q_examples, q_sections = _extract_narrative_refs(query)
        if not (q_examples or q_sections):
            self._cache_put(cache_key, [])
            return []

        matched_by_id: Dict[str, Dict[str, Any]] = {}
        for num in q_examples:
            pat = re.compile(rf"\bExample\s+{re.escape(num)}\b", re.IGNORECASE)
            def_pat = re.compile(
                rf"(?:\*\*\s*Example\s+{re.escape(num)}\b|(?:^|\n)\s*[∗_*\s]*Example\s+{re.escape(num)}\s*[:.\-])",
                re.IGNORECASE,
            )
            def_body_hits: List[Dict[str, Any]] = []
            def_any_hits: List[Dict[str, Any]] = []
            prose_body_hits: List[Dict[str, Any]] = []
            body_hits: List[Dict[str, Any]] = []
            any_hits: List[Dict[str, Any]] = []
            for chunk in bm25_chunks:
                if not self._matches_filters(chunk, chapter_no, page_no):
                    continue
                if chunk.get("chunk_type") not in ("text", "formula"):
                    continue
                txt = chunk.get("text", "")
                m = pat.search(txt)
                if not m:
                    continue
                any_hits.append(chunk)
                words_after = len(txt[m.end():].split())
                has_body = words_after >= 15
                if has_body:
                    body_hits.append(chunk)
                incidental = _is_incidental_example_mention(txt, m, num)
                is_def = bool(def_pat.search(txt)) and not incidental
                if is_def:
                    def_any_hits.append(chunk)
                    if has_body:
                        def_body_hits.append(chunk)
                elif not incidental and has_body:
                    prose_body_hits.append(chunk)
            chosen = def_body_hits or def_any_hits or prose_body_hits or body_hits or any_hits
            for c in chosen:
                matched_by_id[c.get("chunk_id", "")] = c

        for sec in q_sections:
            sec_pat = re.compile(rf"^[#∗_*\s]*(?:Section\s+)?{re.escape(sec)}\b", re.IGNORECASE)
            sec_text_pat = re.compile(
                rf"(?:^|\n)\s*(?:#{{1,6}}\s*|[∗_*\s]*\*\*\s*[∗_*\s]*){re.escape(sec)}\b",
                re.IGNORECASE,
            )
            sec_meta_hits: List[Dict[str, Any]] = []
            sec_text_hits: List[Dict[str, Any]] = []
            for chunk in bm25_chunks:
                if not self._matches_filters(chunk, chapter_no, page_no):
                    continue
                c_sec_no = str(chunk.get("section_no") or "").lower()
                c_sec_title = str(chunk.get("section_title") or "").strip()
                if c_sec_no == sec or (c_sec_title and sec_pat.match(c_sec_title)):
                    sec_meta_hits.append(chunk)
                elif not sec_meta_hits:
                    txt = chunk.get("text", "")
                    if sec_text_pat.search(txt):
                        sec_text_hits.append(chunk)
            for c in (sec_meta_hits or sec_text_hits):
                matched_by_id[c.get("chunk_id", "")] = c

        out = list(matched_by_id.values())
        self._cache_put(cache_key, list(out))
        return out

    def _raw_cfg(self) -> Dict[str, Any]:
        cfg = getattr(self, "cfg", None)
        if cfg is None:
            return {}
        raw = cfg.raw if hasattr(cfg, "raw") else cfg
        return raw if isinstance(raw, dict) else {}

    def _rrf_fuse(
        self,
        dense_cands: List[Dict[str, Any]],
        bm25_cands: List[Dict[str, Any]],
        label_cands: Optional[List[Dict[str, Any]]] = None,
        narrative_cands: Optional[List[Dict[str, Any]]] = None,
        extra_dense_pools: Optional[List[List[Dict[str, Any]]]] = None,
        extra_bm25_pools: Optional[List[List[Dict[str, Any]]]] = None,
    ) -> List[Dict[str, Any]]:
        k = int(getattr(self, "rrf_k", 60))
        dense_w = float(getattr(self, "dense_weight", 1.0))
        bm25_w = float(getattr(self, "bm25_weight", 1.0))
        label_b = float(getattr(self, "label_boost", 0.05))
        narr_boost = float(getattr(self, "section_example_boost", 0.0) or 0.0)

        scores: Dict[str, float] = defaultdict(float)
        chunk_lookup: Dict[str, Dict[str, Any]] = {}

        for pool in [dense_cands, *(extra_dense_pools or [])]:
            for rank, c in enumerate(pool, start=1):
                cid = c.get("chunk_id", "")
                scores[cid] += dense_w / (k + rank)
                if cid not in chunk_lookup:
                    chunk_lookup[cid] = c

        for pool in [bm25_cands, *(extra_bm25_pools or [])]:
            for rank, c in enumerate(pool, start=1):
                cid = c.get("chunk_id", "")
                scores[cid] += bm25_w / (k + rank)
                if cid not in chunk_lookup:
                    chunk_lookup[cid] = c

        seen_labels: Set[str] = set()
        for c in (label_cands or []):
            cid = c.get("chunk_id", "")
            if cid in seen_labels:
                continue
            seen_labels.add(cid)
            scores[cid] += label_b
            if cid not in chunk_lookup:
                chunk_lookup[cid] = c

        seen_narr: Set[str] = set()
        for c in (narrative_cands or []):
            cid = c.get("chunk_id", "")
            if cid in seen_narr:
                continue
            seen_narr.add(cid)
            scores[cid] += narr_boost
            if cid not in chunk_lookup:
                chunk_lookup[cid] = c

        fused = sorted(scores.items(), key=lambda x: -x[1])
        result = []
        for rank, (cid, rrf_score) in enumerate(fused, start=1):
            c = dict(chunk_lookup[cid])
            c["score"] = rrf_score
            c["rrf_score"] = rrf_score
            c["rank"] = rank
            result.append(c)
        return result

    def _rerank_parents(
        self,
        query: str,
        parent_candidates: List[Dict[str, Any]],
        max_parents: int,
        max_words: int,
    ) -> List[Dict[str, Any]]:
        """Score child-anchored & sliding parent windows (<=max_length tokens), max-pool, and blend with RRF rank."""
        if not parent_candidates:
            return []
        raw = self._raw_cfg()
        tokenizer = getattr(self.reranker, "tokenizer", None)
        all_pairs: List[Tuple[str, str]] = []
        pair_owner: List[int] = []

        rrf_k = max(1, int(getattr(self, "rrf_k", raw.get("RRF_K", 60))))
        rerank_w = float(getattr(self, "reranker_weight", raw.get("RERANKER_WEIGHT", 0.5)))
        ce_rrf_k = max(1, int(getattr(self, "reranker_ce_rrf_k", raw.get("RERANKER_CE_RRF_K", 60))))
        top_cand_limit = int(getattr(self, "reranker_window_top_candidates", raw.get("RERANKER_WINDOW_TOP_CANDIDATES", 5)))
        max_windows = max(1, int(getattr(self, "reranker_max_windows", raw.get("RERANKER_MAX_WINDOWS_PER_PARENT", 2))))
        win_chars = int(getattr(self, "reranker_window_chars", raw.get("RERANKER_WINDOW_CHARS", 1600)))
        win_stride = int(getattr(self, "reranker_window_stride", raw.get("RERANKER_WINDOW_STRIDE", 1200)))
        max_len = int(getattr(self, "reranker_max_length", raw.get("RERANKER_MAX_LENGTH", 512)))

        reranker_id = id(getattr(self, "reranker", None))
        ce_scores = [float("-inf")] * len(parent_candidates)
        uncached_keys: Dict[int, Tuple[Any, ...]] = {}
        q_ids = None
        chunk_map = getattr(self, "chunk_map", None)

        for idx, p in enumerate(parent_candidates):
            max_w = max_windows if idx < top_cand_limit else 1
            p_key = (
                "ce_parent",
                reranker_id,
                query,
                p.get("parent_id"),
                p.get("source_child_id"),
                p.get("source_child_text") or "",
                len(p.get("text", "")),
                max_w,
                win_chars,
                win_stride,
                max_len,
            )
            cached_val = self._cache_get(p_key)
            if cached_val is not None:
                ce_scores[idx] = float(cached_val)
                continue
            uncached_keys[idx] = p_key
            if q_ids is None and tokenizer is not None:
                q_ids = _encode_no_special(tokenizer, query)
            anchor_text = p.get("source_child_text")
            if not anchor_text and isinstance(chunk_map, dict):
                cid = p.get("source_child_id")
                if cid and cid in chunk_map:
                    anchor_text = chunk_map[cid].get("text")
            wins = _split_reranker_windows(
                query,
                p.get("text", ""),
                tokenizer=tokenizer,
                window_chars=win_chars,
                stride=win_stride,
                max_tokens=max_len,
                anchor_text=anchor_text,
                max_windows=max_w,
                query_token_ids=q_ids,
            )[:max_w]
            for w in wins:
                all_pairs.append((query, w))
                pair_owner.append(idx)

        if all_pairs:
            raw_scores = self.reranker.predict(all_pairs)
            for owner_idx, sc in zip(pair_owner, raw_scores):
                val = float(sc)
                if val > ce_scores[owner_idx]:
                    ce_scores[owner_idx] = val
        for idx, p_key in uncached_keys.items():
            self._cache_put(p_key, ce_scores[idx], max_entries=64)

        # Store CE score on each parent for retrieval_confidence (Step 4)
        for idx, p in enumerate(parent_candidates):
            p["ce_score"] = ce_scores[idx]

        blended: Dict[str, float] = {}
        for rk_orig, p in enumerate(parent_candidates, start=1):
            blended[p["parent_id"]] = 1.0 / (rrf_k + rk_orig)

        ranked_ce = sorted(range(len(ce_scores)), key=lambda idx: (-float(ce_scores[idx]), idx))
        for rk_ce, idx in enumerate(ranked_ce, start=1):
            pid = parent_candidates[idx]["parent_id"]
            blended[pid] += rerank_w / (ce_rrf_k + rk_ce)

        reordered = sorted(parent_candidates, key=lambda p: -blended[p["parent_id"]])
        final_parents: List[Dict[str, Any]] = []
        total_words = 0
        for p in reordered:
            p_wc = p.get("word_count", len(p.get("text", "").split()))
            if final_parents and total_words + p_wc > max_words:
                break
            final_parents.append(p)
            total_words += p_wc
            if len(final_parents) >= max_parents:
                break
        return final_parents

    @staticmethod
    def _get_subqueries(query: str, max_subqueries: int = 3) -> List[str]:
        """Decompose multi-part/comparison/multi-ref query into <= max_subqueries unique strings."""
        fn = decompose_query
        if fn is None:
            try:
                from src.rag.retrieval.decompose import decompose_query as dynamic_fn
                fn = dynamic_fn
            except ImportError:
                return [query]
        try:
            raw_subs = fn(query, max_subqueries=max_subqueries)
        except TypeError:
            raw_subs = fn(query)
        out: List[str] = []
        seen: Set[str] = set()
        for s in (raw_subs or []):
            cleaned = re.sub(r"\s+", " ", str(s)).strip()
            key = cleaned.lower()
            if cleaned and key not in seen:
                seen.add(key)
                out.append(cleaned)
            if len(out) >= max_subqueries:
                break
        return out or [query]

    def _retrieve_fused_children(
        self,
        query: str,
        pool_size: int,
        chapter_no: Optional[int] = None,
        page_no: Optional[int] = None,
        query_filters: Optional[Dict[str, Any]] = None,
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
        """Retrieve dense+BM25+label pools (with optional Step 6 decomposition) and fuse via RRF."""
        raw = self._raw_cfg()
        dense_cands = self._dense_candidates(query, n=pool_size, filters=query_filters)
        bm25_cands = self._bm25_candidates(
            query,
            n=pool_size,
            chapter_no=chapter_no,
            page_no=page_no,
        )
        label_cands = list(self._label_matches(query, chapter_no=chapter_no, page_no=page_no))
        narrative_cands = list(self._narrative_label_matches(query, chapter_no=chapter_no, page_no=page_no))

        extra_dense_pools: List[List[Dict[str, Any]]] = []
        extra_bm25_pools: List[List[Dict[str, Any]]] = []

        decomp_enabled = bool(
            raw.get("QUERY_DECOMPOSITION_ENABLED", getattr(self, "query_decomposition_enabled", False))
        )
        if decomp_enabled:
            max_subs = max(
                1,
                min(
                    3,
                    int(raw.get("QUERY_DECOMPOSITION_MAX_SUBQUERIES", getattr(self, "query_decomposition_max_subqueries", 3))),
                ),
            )
            sub_queries = self._get_subqueries(query, max_subqueries=max_subs)
            if len(sub_queries) > 1:
                seen_label_ids = {c.get("chunk_id", "") for c in label_cands}
                seen_narr_ids = {c.get("chunk_id", "") for c in narrative_cands}
                q_norm = re.sub(r"\s+", " ", query).strip().lower()
                for sq in sub_queries[:max_subs]:
                    if sq.lower() != q_norm:
                        extra_dense_pools.append(
                            self._dense_candidates(sq, n=pool_size, filters=query_filters)
                        )
                        extra_bm25_pools.append(
                            self._bm25_candidates(sq, n=pool_size, chapter_no=chapter_no, page_no=page_no)
                        )
                    for c in self._label_matches(sq, chapter_no=chapter_no, page_no=page_no):
                        cid = c.get("chunk_id", "")
                        if cid not in seen_label_ids:
                            seen_label_ids.add(cid)
                            label_cands.append(c)
                    for c in self._narrative_label_matches(sq, chapter_no=chapter_no, page_no=page_no):
                        cid = c.get("chunk_id", "")
                        if cid not in seen_narr_ids:
                            seen_narr_ids.add(cid)
                            narrative_cands.append(c)

        fuse_kwargs: Dict[str, Any] = {}
        if narrative_cands:
            fuse_kwargs["narrative_cands"] = narrative_cands
        if extra_dense_pools:
            fuse_kwargs["extra_dense_pools"] = extra_dense_pools
        if extra_bm25_pools:
            fuse_kwargs["extra_bm25_pools"] = extra_bm25_pools

        if fuse_kwargs:
            fused = self._rrf_fuse(dense_cands, bm25_cands, label_cands, **fuse_kwargs)
        else:
            fused = self._rrf_fuse(dense_cands, bm25_cands, label_cands)

        return fused, dense_cands, bm25_cands, label_cands

    @staticmethod
    def _is_pure_explicit_label_query(query: str, label_cands: List[Dict[str, Any]]) -> bool:
        """Return True iff query solely targets explicit Figure/Table/Equation refs matched by label_cands."""
        if not label_cands:
            return False
        q_figs, q_tbls, q_eqs = _extract_explicit_refs(query)
        q_examples, q_sections = _extract_narrative_refs(query)
        if q_examples or q_sections:
            return False
        total_refs = len(q_figs) + len(q_tbls) + len(q_eqs)
        if total_refs == 0:
            return False

        # If multiple explicit refs were requested, verify all have label matches when metadata exists
        if total_refs > 1:
            matched_figs: Set[str] = set()
            matched_tbls: Set[str] = set()
            matched_eqs: Set[str] = set()
            has_ref_metadata = False
            for c in label_cands:
                ctype = c.get("chunk_type")
                txt = c.get("text") or ""
                if ctype == "figure":
                    lbl = ((c.get("figure_info") or {}).get("label") or "").lower()
                    for num in q_figs:
                        if lbl == f"figure {num}" or re.search(rf"\b(?:Figure|Fig\.?)\s+{re.escape(num)}\b", txt, re.I):
                            matched_figs.add(num)
                            has_ref_metadata = True
                elif ctype == "table":
                    cap = ((c.get("table_info") or {}).get("caption") or "").lower()
                    for num in q_tbls:
                        if re.search(rf"\b(?:Table|Tab\.?)\s+{re.escape(num)}\b", cap or txt, re.I):
                            matched_tbls.add(num)
                            has_ref_metadata = True
                elif ctype == "formula":
                    eq_no = str((c.get("formula_info") or {}).get("equation_number") or "").lower()
                    if eq_no in q_eqs:
                        matched_eqs.add(eq_no)
                        has_ref_metadata = True
            if has_ref_metadata and (
                len(matched_figs) < len(q_figs)
                or len(matched_tbls) < len(q_tbls)
                or len(matched_eqs) < len(q_eqs)
            ):
                return False
            if not has_ref_metadata and len(label_cands) < total_refs:
                return False

        stripped = re.sub(
            r"\b(?:figure|fig\.?|table|tab\.?|equation|eq\.?)\s*\(?\d+(?:\.\d+)?\)?",
            " ",
            query,
            flags=re.IGNORECASE,
        )
        rem_tokens = [t for t in tokenize_bm25(stripped) if t not in _LABEL_QUERY_FILLER]
        return len(rem_tokens) == 0

    def retrieve_candidates(
        self,
        query: str,
        n: int = 40,
        filters: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        """Return fused child chunks sorted descending by score."""
        chapter_no = filters.get("chapter_no") if filters else None
        fused, _, _, _ = self._retrieve_fused_children(
            query,
            pool_size=n,
            chapter_no=chapter_no,
            query_filters=filters,
        )
        return fused[:n]

    def retrieve(
        self,
        query: str,
        k: Optional[int] = None,
        chapter_no: Optional[int] = None,
        page_no: Optional[int] = None,
        candidate_pool_size: Optional[int] = None,
        mode: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Execute hybrid retrieval + label boost + optional parent CrossEncoder reranking."""
        raw = self._raw_cfg()
        final_k = k if k is not None else getattr(self, "k", int(raw.get("TOP_K", 5)))
        pool_size = candidate_pool_size or raw.get("CANDIDATE_POOL_SIZE", 40)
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

        fused, dense_cands, bm25_cands, label_cands = self._retrieve_fused_children(
            query,
            pool_size=pool_size,
            chapter_no=chapter_no,
            page_no=page_no,
            query_filters=query_filters,
        )

        top1_dense = float(dense_cands[0]["score"]) if dense_cands and "score" in dense_cands[0] else None
        top1_bm25 = float(bm25_cands[0]["score"]) if bm25_cands and "score" in bm25_cands[0] else None
        top1_rrf = float(fused[0]["score"]) if fused and "score" in fused[0] else None
        has_labels = bool(label_cands)

        top_child_type = fused[0].get("chunk_type", "text") if fused else "text"
        allowed_types = ("text", "formula", "table") if self.reranker_include_tables else ("text", "formula")
        has_table_top = self.reranker_include_tables and any(
            c.get("chunk_type") == "table" for c in fused[:5]
        )

        from src.rag.generation.abstention import attach_retrieval_confidence, compute_cov_idf

        wide_parents = expand_to_parents(
            fused,
            self.parents,
            max_parents=max(final_k, self.rerank_top_parents),
            max_words=100000,
        )

        label_parent_ids: Set[str] = set()
        for c in label_cands:
            c_meta = c.get("metadata") if isinstance(c.get("metadata"), dict) else {}
            pid = c.get("parent_id") or c_meta.get("parent_id")
            if pid:
                label_parent_ids.add(pid)

        pinned_parents = [p for p in wide_parents if p.get("parent_id") in label_parent_ids]
        tail_parents = [p for p in wide_parents if p.get("parent_id") not in label_parent_ids]

        should_rerank = (
            self.reranker is not None
            and self.reranker_weight > 0
            and not label_cands
            and (top_child_type in allowed_types or has_table_top)
        )

        should_rerank_tail = False
        if label_cands and self.reranker is not None and self.reranker_weight > 0:
            tail_types = [
                c.get("chunk_type", "text")
                for c in fused
                if (c.get("parent_id") or (c.get("metadata") or {}).get("parent_id")) not in label_parent_ids
            ]
            tail_has_allowed = any(ct in allowed_types for ct in tail_types[:5])
            is_pure_full_label = self._is_pure_explicit_label_query(query, label_cands)
            should_rerank_tail = (
                len(pinned_parents) < final_k
                and len(tail_parents) >= 2
                and not is_pure_full_label
                and tail_has_allowed
            )

        df = getattr(self, "_bm25_df", None)
        num_docs = getattr(self, "_bm25_num_docs", None)
        allow_math = getattr(self, "bm25_allow_math_symbols", False)

        cov_idf_top5 = compute_cov_idf(
            query,
            wide_parents[:5],
            df=df,
            num_docs=num_docs,
            allow_math_symbols=allow_math,
        )

        abstention_gate_enabled = bool(raw.get("ABSTENTION_GATE_ENABLED", False))
        rerank_for_abstention = (
            abstention_gate_enabled
            and self.reranker is not None
            and not label_cands
            and not should_rerank
            and (cov_idf_top5 < 0.55 or (top1_dense is not None and top1_dense < 0.70))
        )

        reranked = False
        if (should_rerank or rerank_for_abstention) and wide_parents:
            final_parents = self._rerank_parents(query, wide_parents, final_k, max_words)
            reranked = True
        elif should_rerank_tail and tail_parents:
            final_parents = []
            total_words = 0
            for p in pinned_parents:
                p_wc = p.get("word_count", len(p.get("text", "").split()))
                if final_parents and total_words + p_wc > max_words:
                    break
                final_parents.append(p)
                total_words += p_wc
                if len(final_parents) >= final_k:
                    break

            remaining_k = final_k - len(final_parents)
            remaining_words = max(0, max_words - total_words)
            if remaining_k > 0 and remaining_words > 0:
                reranked_tail = self._rerank_parents(query, tail_parents, remaining_k, remaining_words)
                for p in reranked_tail:
                    p_wc = p.get("word_count", len(p.get("text", "").split()))
                    if final_parents and total_words + p_wc > max_words:
                        break
                    final_parents.append(p)
                    total_words += p_wc
                    if len(final_parents) >= final_k:
                        break
            reranked = True
        else:
            final_parents = expand_to_parents(
                fused,
                self.parents,
                max_parents=final_k,
                max_words=max_words,
            )

        max_ce = None
        if reranked:
            scored_pool = list(wide_parents) + list(final_parents) if wide_parents else final_parents
            ce_vals = [
                float(p["ce_score"])
                for p in scored_pool
                if p.get("ce_score") is not None and math.isfinite(float(p["ce_score"]))
            ]
            if ce_vals:
                max_ce = max(ce_vals)

            if final_parents:
                cov_idf_top5 = compute_cov_idf(
                    query,
                    final_parents[:5],
                    df=df,
                    num_docs=num_docs,
                    allow_math_symbols=allow_math,
                )

        attach_retrieval_confidence(
            final_parents,
            query=query,
            max_ce=max_ce,
            top1_dense=top1_dense,
            top1_bm25=top1_bm25,
            top1_rrf=top1_rrf,
            has_labels=has_labels,
            reranked=reranked,
            df=df,
            num_docs=num_docs,
            allow_math_symbols=allow_math,
            cov_idf_top5=cov_idf_top5,
        )

        return final_parents
