"""
decompose.py — Zero-LLM deterministic query decomposer for multi-part, comparison,
and multi-reference textbook questions.

Triggers ONLY on explicit structural patterns:
  (a) Multiple numbered references (e.g., "Section 14.3, 14.4, and 14.6",
      "Equation (5.8) and Equation (5.9)")
  (b) Explicit comparison clauses (e.g., "compare A and/with B",
      "difference between A and B", "advantages of X over Y")
  (c) >= 2 question marks or coordinated sub-questions ("... and how/what/why ...?")

Single-topic queries are always returned unchanged.
"""

from __future__ import annotations

import re
from typing import List, Optional


_REF_KIND_MAP = {
    "section": "Section",
    "sections": "Section",
    "sec": "Section",
    "equation": "Equation",
    "equations": "Equation",
    "eq": "Equation",
    "eqs": "Equation",
    "figure": "Figure",
    "figures": "Figure",
    "fig": "Figure",
    "figs": "Figure",
    "table": "Table",
    "tables": "Table",
    "tab": "Table",
    "tabs": "Table",
    "example": "Example",
    "examples": "Example",
    "ex": "Example",
    "exs": "Example",
}

_KIND_PAT = (
    r"(?:Sections?|Sec\.?|Equations?|Eqs?\.?|Figures?|Figs?\.?|Tables?|Tabs?\.?|Examples?|Exs?\.?)"
)
_REF_NUM_PAT = r"\(?\d+(?:\.\d+)*\)?"
_SINGLE_REF_PAT = rf"(?P<kind>{_KIND_PAT})\s*(?P<num>{_REF_NUM_PAT})"
_REF_SEP_PAT = r"(?:\s*,\s*(?:(?:and|or)\s+)?|\s+(?:and|or|&|with|to|vs\.?|versus)\s+)"

# Contiguous chain of >= 2 numbered references joined by coordinating/comparison separators.
# Intentionally excludes subordinate locatives ("Equation (4.7) in Section 4.3").
_REF_CHAIN_RE = re.compile(
    rf"{_KIND_PAT}\s*{_REF_NUM_PAT}"
    rf"(?:{_REF_SEP_PAT}(?:{_KIND_PAT}\s*)?{_REF_NUM_PAT})+",
    re.IGNORECASE,
)

_COMPARE_LEAD_RE = re.compile(
    r"^(?:please\s+)?(?:compare(?:\s+and\s+contrast)?|contrast|"
    r"(?:what\s+(?:is|are)\s+the\s+(?:key\s+|main\s+|major\s+)?(?:differences?|distinctions?)\s+between)|"
    r"(?:explain\s+the\s+(?:differences?|distinctions?)\s+between)|"
    r"(?:differences?|distinctions?)\s+between)\b[\s:]*",
    re.IGNORECASE,
)

# Coordinated sub-question splitters: require an explicit finite/auxiliary question form
# so infinitives ("what to do and how to map") are never split.
_WH_CLAUSE_START = (
    r"(?:"
    r"(?:what|which)\s+(?:[a-z0-9_-]+\s+){0,3}"
    r"(?:is|are|was|were|do|does|did|can|could|will|would|should|has|have|had|may|might)\b"
    r"|(?:what|which)\s+(?:happens|occurs|causes|determines|distinguishes|defines|differs|makes|"
    r"reduces|increases|prevents|allows|means)\b"
    r"|(?:how|why|when|where)\s+(?:is|are|was|were|do|does|did|can|could|will|would|should|has|have|had|may|might)\b"
    r")"
)
_COORD_SPLIT_RE = re.compile(
    rf"(?:,\s*(?:and|or)\s+|;\s*(?:and\s+)?|,\s+|\s+(?:and|or)\s+)(?={_WH_CLAUSE_START})",
    re.IGNORECASE,
)

_TRAILING_SCOPE_RE = re.compile(
    r",?\s+(?:in\s+terms\s+of|with\s+respect\s+to|regarding|in\s+the\s+context\s+of)\s+.+$",
    re.IGNORECASE,
)

_COMPARE_CMD_RE = re.compile(
    r"^(?:please\s+)?(?:compare(?:\s+and\s+contrast)?|contrast)\s+(?P<body>.+?)[?.!]*$",
    re.IGNORECASE,
)
_DIFF_BETWEEN_RE = re.compile(
    r"^(?:(?:what\s+(?:is|are)\s+the\s+(?:key\s+|main\s+|major\s+)?)|(?:explain\s+the\s+))?"
    r"(?:differences?|distinctions?)\s+between\s+(?P<body>.+?)[?.!]*$",
    re.IGNORECASE,
)
_DISTINGUISH_RE = re.compile(
    r"^(?:how\s+(?:do|can|to)\s+(?:we\s+)?)?distinguish\s+(?:between\s+)?(?P<body>.+?)[?.!]*$",
    re.IGNORECASE,
)
_HOW_DIFFER_RE = re.compile(
    r"^how\s+do(?:es)?\s+(?P<a>.+?)\s+differ\s+from\s+(?P<b>.+?)[?.!]*$",
    re.IGNORECASE,
)
_HOW_AND_DIFFER_RE = re.compile(
    r"^how\s+do(?:es)?\s+(?P<a>.+?)\s+and\s+(?P<b>.+?)\s+differ(?:\s+.+)?[?.!]*$",
    re.IGNORECASE,
)
_ADVANTAGE_OVER_RE = re.compile(
    r"^(?:what\s+(?:are|is)\s+the\s+)?(?:advantages?|disadvantages?|benefits?|drawbacks?|"
    r"strengths|weaknesses|pros|cons)"
    r"(?:\s+of\s+(?P<x>.+?))?\s+(?:over|compared\s+(?:to|with)|vs\.?|versus)\s+(?P<y>.+?)[?.!]*$",
    re.IGNORECASE,
)
_VS_RE = re.compile(
    r"^(?P<a>.+?)\s+(?:vs\.?|versus)\s+(?P<b>.+?)[?.!]*$",
    re.IGNORECASE,
)

_PRONOUNS = frozenset({"it", "they", "them", "this", "that", "these", "those", "one", "ones"})


def _is_valid_target(text: str) -> bool:
    """Return True if extracted comparison target is substantive (not a bare pronoun)."""
    t = text.strip().lower()
    return len(t) >= 2 and t not in _PRONOUNS


def _format_ref(raw_kind: str, raw_num: str) -> str:
    """Normalize a numbered textbook reference such as 'Eq. 5.8' -> 'Equation (5.8)'."""
    norm_kind = _REF_KIND_MAP.get(raw_kind.lower().rstrip("."), raw_kind.strip().title())
    num = raw_num.strip("() ")
    if norm_kind == "Equation":
        return f"Equation ({num})"
    return f"{norm_kind} {num}"


def _clean_item(text: str) -> str:
    """Normalize whitespace and trim dangling punctuation or leading conjunctions."""
    t = re.sub(r"\s+", " ", text).strip()
    t = re.sub(r"^(?:and|or|also|then)\s+", "", t, flags=re.IGNORECASE)
    t = t.strip(" ,;:")
    return t


def _dedupe_subqueries(items: List[str], max_subqueries: int) -> List[str]:
    """Deduplicate sub-queries preserving order and capping at max_subqueries."""
    out: List[str] = []
    seen = set()
    for raw in items:
        s = re.sub(r"\s+", " ", raw).strip()
        s = re.sub(r"\s+([?.!,;:])", r"\1", s)
        if len(s) < 2:
            continue
        key = re.sub(r"[?.!]+$", "", s).strip().lower()
        if key in seen:
            continue
        seen.add(key)
        out.append(s)
        if len(out) >= max_subqueries:
            break
    return out


def _split_list_targets(body: str) -> List[str]:
    """Split coordinated comparison targets while respecting asymmetric separators first."""
    cleaned = _TRAILING_SCOPE_RE.sub("", body).strip(" ,;:.?!")
    if not cleaned:
        return []
    # Prefer explicit asymmetric separator ("A and B with C" -> ["A and B", "C"])
    asym = re.split(r"\s+(?:with|to|vs\.?|versus|from)\s+", cleaned, maxsplit=1, flags=re.IGNORECASE)
    if len(asym) == 2 and all(len(_clean_item(p)) >= 2 for p in asym):
        return [_clean_item(p) for p in asym]
    # Otherwise split comma / "and" lists ("A, B, and C" or "A and B")
    parts = re.split(r"\s*,\s*(?:and\s+)?|\s+and\s+", cleaned, flags=re.IGNORECASE)
    parts = [_clean_item(p) for p in parts if len(_clean_item(p)) >= 2]
    return parts


def _extract_ref_chain_subqueries(q: str) -> Optional[List[str]]:
    """Pattern (a): expand multiple numbered references into individual sub-queries."""
    m = _REF_CHAIN_RE.search(q)
    if not m:
        return None

    span_text = m.group(0)
    # Parse each ref in the chain, propagating the most recent explicit kind
    tokens = re.split(_REF_SEP_PAT, span_text)
    refs: List[str] = []
    last_kind: Optional[str] = None
    for tok in tokens:
        tok = tok.strip()
        if not tok:
            continue
        single = re.fullmatch(_SINGLE_REF_PAT, tok, re.IGNORECASE)
        if single:
            last_kind = single.group("kind")
            refs.append(_format_ref(last_kind, single.group("num")))
        elif last_kind and re.fullmatch(_REF_NUM_PAT, tok):
            refs.append(_format_ref(last_kind, tok))

    if len(refs) < 2:
        return None

    prefix = q[: m.start()].strip()
    suffix = q[m.end() :].strip()
    stripped_prefix = _COMPARE_LEAD_RE.sub("", prefix).strip()

    subqueries: List[str] = []
    for ref in refs:
        if prefix and not stripped_prefix:
            # Pure comparison lead ("Compare Section 14.3, 14.4, and 14.6"): keep clean ref + any trailing topic
            tail = suffix.rstrip("?.! ").strip()
            sq = f"{ref} {tail}".strip() if tail else ref
        else:
            sq = f"{prefix} {ref} {suffix}".strip()
            sq = re.sub(r"\s+([?.!,;:])", r"\1", sq)
        subqueries.append(sq)
    return subqueries


def _extract_comparison_subqueries(q: str) -> Optional[List[str]]:
    """Pattern (b): extract comparison targets from explicit comparison clauses."""
    for pat in (_COMPARE_CMD_RE, _DIFF_BETWEEN_RE, _DISTINGUISH_RE):
        m = pat.match(q)
        if m:
            parts = [p for p in _split_list_targets(m.group("body")) if _is_valid_target(p)]
            if len(parts) >= 2:
                return parts

    m = _HOW_DIFFER_RE.match(q)
    if m:
        a, b = _clean_item(m.group("a")), _clean_item(_TRAILING_SCOPE_RE.sub("", m.group("b")))
        if _is_valid_target(a) and _is_valid_target(b):
            return [a, b]

    m = _HOW_AND_DIFFER_RE.match(q)
    if m:
        a, b = _clean_item(m.group("a")), _clean_item(m.group("b"))
        if _is_valid_target(a) and _is_valid_target(b):
            return [a, b]

    m = _ADVANTAGE_OVER_RE.match(q)
    if m:
        x_raw = m.group("x")
        y_raw = _TRAILING_SCOPE_RE.sub("", m.group("y"))
        y_parts = [p for p in _split_list_targets(y_raw) if _is_valid_target(p)]
        if not y_parts:
            y_clean = _clean_item(y_raw)
            y_parts = [y_clean] if _is_valid_target(y_clean) else []
        if x_raw:
            x_clean = _clean_item(x_raw)
            if _is_valid_target(x_clean) and y_parts:
                return [x_clean] + y_parts
        elif len(y_parts) >= 2:
            return y_parts

    m = _VS_RE.match(q)
    if m:
        a = _clean_item(m.group("a"))
        b = _clean_item(_TRAILING_SCOPE_RE.sub("", m.group("b")))
        if _is_valid_target(a) and _is_valid_target(b) and a.lower() not in {"what", "which", "compare"}:
            return [a, b]

    return None


def _extract_coordinated_subquestions(q: str) -> Optional[List[str]]:
    """Pattern (c2): split coordinated sub-questions ('... and how/what/why ...?')."""
    # Require an actual question form or multi-part question mark
    if not ("?" in q or re.match(r"^(?:what|how|why|when|where|which|explain|describe)\b", q, re.I)):
        return None
    parts = _COORD_SPLIT_RE.split(q)
    if len(parts) < 2:
        return None

    cleaned: List[str] = []
    ends_with_q = q.rstrip().endswith("?")
    for idx, part in enumerate(parts):
        p = _clean_item(part)
        if len(p.split()) < 3:
            return None
        if idx > 0 and p and p[0].islower():
            p = p[0].upper() + p[1:]
        if ends_with_q and not p.endswith(("?", ".")):
            p = p + "?"
        cleaned.append(p)
    return cleaned if len(cleaned) >= 2 else None


def _split_multi_question_marks(q: str) -> Optional[List[str]]:
    """Pattern (c1): split questions containing >= 2 distinct '?' sentences."""
    if q.count("?") < 2:
        return None
    raw_parts = re.findall(r"[^?]+\?", q)
    trailing = re.sub(r"^.*\?", "", q).strip()
    parts: List[str] = []
    for raw in raw_parts:
        p = _clean_item(raw.rstrip("?").strip())
        if len(p.split()) >= 2:
            if p[0].islower():
                p = p[0].upper() + p[1:]
            parts.append(p + "?")
    if trailing and len(trailing.split()) >= 3:
        t = _clean_item(trailing)
        if t and t[0].islower():
            t = t[0].upper() + t[1:]
        parts.append(t)
    return parts if len(parts) >= 2 else None


def _expand_clause(clause: str, max_subqueries: int) -> List[str]:
    """Expand a single clause if it matches pattern (a), (c2), or (b); else return [clause]."""
    for extractor in (
        _extract_ref_chain_subqueries,
        _extract_coordinated_subquestions,
        _extract_comparison_subqueries,
    ):
        res = extractor(clause)
        if res and len(res) > 1:
            return _dedupe_subqueries(res, max_subqueries)
    return [clause]


def decompose_query(question: str, max_subqueries: int = 3) -> List[str]:
    """
    Deterministically decompose a multi-part, comparison, or multi-reference query
    into up to `max_subqueries` focused retrieval sub-queries without LLM calls.

    Single-topic queries are returned unchanged as `[question.strip()]`.
    """
    q_clean = re.sub(r"\s+", " ", (question or "")).strip()
    if not q_clean:
        return []
    if max_subqueries <= 1:
        return [q_clean]

    # 1. Multiple question marks (>= 2 distinct '?' sentences)
    multi_q = _split_multi_question_marks(q_clean)
    if multi_q:
        expanded: List[str] = []
        for seg in multi_q:
            # Expand individual clauses further only if budget remains
            sub = _expand_clause(seg, max_subqueries)
            expanded.extend(sub)
        deduped = _dedupe_subqueries(expanded, max_subqueries)
        return deduped if len(deduped) > 1 else [q_clean]

    # 2. Coordinated sub-questions ("... and how/what/why ...?")
    coord = _extract_coordinated_subquestions(q_clean)
    if coord:
        expanded = []
        for seg in coord:
            sub = _expand_clause(seg, max_subqueries)
            expanded.extend(sub)
        deduped = _dedupe_subqueries(expanded, max_subqueries)
        return deduped if len(deduped) > 1 else [q_clean]

    # 3. Multiple numbered references ("Section 14.3, 14.4, and 14.6", "Equation (5.8) and (5.9)")
    refs = _extract_ref_chain_subqueries(q_clean)
    if refs:
        deduped = _dedupe_subqueries(refs, max_subqueries)
        return deduped if len(deduped) > 1 else [q_clean]

    # 4. Explicit comparison clauses ("compare A and/with B", "difference between A and B", "advantages of X over Y")
    comp = _extract_comparison_subqueries(q_clean)
    if comp:
        deduped = _dedupe_subqueries(comp, max_subqueries)
        return deduped if len(deduped) > 1 else [q_clean]

    # Single-topic query: never mutate
    return [q_clean]


def should_decompose(question: str) -> bool:
    """Return True iff `question` matches an explicit multi-part/comparison/multi-ref pattern."""
    return len(decompose_query(question)) > 1
