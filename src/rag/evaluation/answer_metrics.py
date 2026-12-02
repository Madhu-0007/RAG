"""
answer_metrics.py — NLI text/sentence normalization and citation extraction.
"""

import re
from typing import Any, Dict, List

# Matches [S1], [S1, S2], (S1), (S1, S2), [1], and bare "| S1" citation tags.
CIT_TAG_RE = re.compile(
    r"\[(?:S\d+(?:\.\d+)?(?:\s*[,;]\s*S\d+(?:\.\d+)?)*)\]"
    r"|\((?:S\d+(?:\.\d+)?(?:\s*[,;]\s*S\d+(?:\.\d+)?)*)\)"
    r"|\[\d+\]"
    r"|(?:(?<=\s)|\A)\|\s*S\d+(?:\.\d+)?(?=[\s.,;:!?)\]]|\Z)"
)

# Matches leaked context headers such as "[S1] Chapter 9, Section 9.3 | parent_section"
_CONTEXT_HEADER_RE = re.compile(
    r"(?m)^(?:\[S\d+\]\s*)?Chapter\s+\d+[^\n]*\|\s*[A-Za-z_][A-Za-z0-9_ ]*\s*$"
)

# Abbreviations whose trailing period must not trigger sentence boundaries.
_ABBREV_RE = re.compile(
    r"\b(Figs?|Eqs?|Tabs?|Ex|Secs?|Chap|Ch|Ref|Def|Thm|Alg|Prop|Cor|Lem|Rem|No|vs|pp|et\s+al)\.",
    re.IGNORECASE,
)
_DOTTED_ABBREV_RE = re.compile(r"\b(s\.t|i\.e|e\.g)\.", re.IGNORECASE)
_PAGE_ABBREV_RE = re.compile(r"\bp\.(?=\s*\d)", re.IGNORECASE)

_PYSBD_SEGMENTER = None


def _get_pysbd_segmenter():
    """Lazily initialize pysbd.Segmenter, returning None if unavailable."""
    global _PYSBD_SEGMENTER
    if _PYSBD_SEGMENTER is None:
        try:
            import pysbd
            _PYSBD_SEGMENTER = pysbd.Segmenter(language="en", clean=False)
        except Exception:
            _PYSBD_SEGMENTER = False
    return None if _PYSBD_SEGMENTER is False else _PYSBD_SEGMENTER


def _strip_safe_markdown(text: str) -> str:
    """Strip markdown formatting while preserving math '>' and '|' operators."""
    t = text or ""
    t = _CONTEXT_HEADER_RE.sub("", t)
    t = CIT_TAG_RE.sub(" ", t)
    t = re.sub(
        r"<!--[\s\S]*?-->|</?(?:u|sup|sub|b|i|em|strong|p|br|span|div|code|pre|a|img|table|thead|tbody|tr|td|th|ul|ol|li|h[1-6]|hr)\b[^>]*>",
        " ",
        t,
        flags=re.I,
    )
    # Heal OCR-split decimals like "0 . 9" or "0. 9" -> "0.9" without crossing line breaks
    t = re.sub(r"(?<=\d)[ \t]*\.[ \t]+(?=\d)|(?<=\d)[ \t]+\.[ \t]*(?=\d)", ".", t)
    # Strip markdown blockquote '>' only at line starts
    t = re.sub(r"(?m)^\s*>+\s?", "", t)
    # Strip markdown table separator rows and table pipe delimiters only on table lines
    t = re.sub(r"(?m)^\s*\|?[\s:\-]+\|[\s:\-|]*$", "", t)
    t = re.sub(
        r"(?m)^(\s*\|.*\s\|.*|\s*\|[^|\n]*\s\|)\s*$",
        lambda m: m.group(0).replace("|", " "),
        t,
    )
    t = re.sub(r"[*_`#]", " ", t)
    return t


def clean_answer_for_nli(text: str) -> str:
    """Clean an answer for NLI evaluation without destroying math '>' or '|'."""
    t = _strip_safe_markdown(text)
    t = re.sub(r"\s+([.,;:!?])", r"\1", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t


def clean_premise_for_nli(text: str) -> str:
    """Clean a context premise for NLI while preserving line breaks for sentence splitting."""
    t = _strip_safe_markdown(text)
    t = re.sub(r"[ \t]+", " ", t)
    t = re.sub(r" *\n *", "\n", t)
    t = re.sub(r"\n{3,}", "\n\n", t).strip()
    return t


def split_textbook_sentences(text: str, min_words: int = 4) -> List[str]:
    """Split textbook/RAG prose into clean sentences using pysbd with math/abbrev guards."""
    if not text:
        return []
    t = clean_premise_for_nli(text)
    if not t:
        return []

    # Merge colon/equation lead-ins and trailing ', where ...' clauses across line breaks
    t = re.sub(r":\s*\n+(?=\S)", ": ", t)
    t = re.sub(r",\s*\n+\s*(where\b)", r", \1", t, flags=re.IGNORECASE)

    # Protect abbreviations from causing false sentence splits
    t = _DOTTED_ABBREV_RE.sub(lambda m: m.group(0).replace(".", "\ue000"), t)
    t = _ABBREV_RE.sub(lambda m: m.group(0).replace(".", "\ue000"), t)
    t = _PAGE_ABBREV_RE.sub(lambda m: m.group(0).replace(".", "\ue000"), t)

    # Move trailing equation labels like ". (4.7)" before the period
    t = re.sub(r"([.!?])[ \t]+(\(\d+\.\d+[a-z]?\))(?=[ \t\n]|$)", r" \2\1", t)

    # Mask inline parentheticals so internal punctuation/abbrevs don't split sentences
    parens: List[str] = []

    def _mask_paren(m):
        inner = m.group(1)
        if inner.strip().endswith((".", "!", "?")) and len(inner.split()) >= 4:
            return m.group(0)
        idx = len(parens)
        parens.append(m.group(0))
        return f"\ue001{idx}\ue002"

    t = re.sub(r"\(([^()\n]{1,160})\)", _mask_paren, t)
    t = re.sub(r"\(([^()\n]{1,160})\)", _mask_paren, t)

    seg = _get_pysbd_segmenter()
    if seg is not None:
        raw_segs = seg.segment(t)
    else:
        raw_segs = re.split(r"(?<=[.!?])\s+|\n{2,}", t)

    out: List[str] = []
    for s in raw_segs:
        for _ in range(2):
            s = re.sub(r"\ue001(\d+)\ue002", lambda m: parens[int(m.group(1))], s)
        s = s.replace("\ue000", ".")
        s = re.sub(r"\s+", " ", s).strip()
        if len(s.split()) >= min_words:
            out.append(s)
    return out


def extract_citations(answer_text: str) -> List[Dict[str, Any]]:
    """Extract citations matching [Chapter X, Section Y, p. Z], [S1, S2], (S1), or | S1."""
    citations: List[Dict[str, Any]] = []
    for m in re.finditer(r"\[([^\]]+)\]", answer_text or ""):
        raw = m.group(1).strip()
        ch_m = re.search(r"Chapter\s+(\d+)", raw, re.IGNORECASE)
        p_m = re.search(r"p(?:p)?\.\s*(\d+)", raw, re.IGNORECASE)
        sec_m = re.search(r"Section\s+([\d\.]+)", raw, re.IGNORECASE)
        s_labels = re.findall(r"\bS(\d+)\b", raw, re.IGNORECASE)
        if s_labels and not (ch_m or p_m or sec_m):
            for s_num in s_labels:
                citations.append({
                    "raw": raw,
                    "chapter": None,
                    "page": None,
                    "section": None,
                    "source_label": f"S{s_num}",
                })
        else:
            citations.append({
                "raw": raw,
                "chapter": int(ch_m.group(1)) if ch_m else None,
                "page": int(p_m.group(1)) if p_m else None,
                "section": sec_m.group(1) if sec_m else None,
                "source_label": f"S{s_labels[0]}" if s_labels else None,
            })

    for m in re.finditer(r"\((S\d+(?:\s*[,;]\s*S\d+)*)\)", answer_text or "", re.IGNORECASE):
        raw = m.group(1).strip()
        for s_num in re.findall(r"\bS(\d+)\b", raw, re.IGNORECASE):
            citations.append({
                "raw": raw,
                "chapter": None,
                "page": None,
                "section": None,
                "source_label": f"S{s_num}",
            })

    for m in re.finditer(r"(?:(?<=\s)|\A)\|\s*(S\d+)(?=[\s.,;:!?)\]]|\Z)", answer_text or "", re.IGNORECASE):
        raw = m.group(0).strip()
        s_num = m.group(1)[1:]
        citations.append({
            "raw": raw,
            "chapter": None,
            "page": None,
            "section": None,
            "source_label": f"S{s_num}",
        })
    return citations
