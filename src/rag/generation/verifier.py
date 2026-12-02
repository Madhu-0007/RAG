"""
verifier.py — Lightweight selective claim-grounding and multi-part completeness auditor.

Runs zero-LLM deterministic checks over `(question, answer, source_records)` and triggers at
most one targeted verification/repair pass when concrete grounding or omission risks appear.
"""

from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional, Set, Tuple

_STOPWORDS: Set[str] = {
    "a", "an", "and", "are", "as", "at", "be", "because", "between", "both", "but",
    "by", "can", "could", "did", "do", "does", "each", "either", "etc", "for", "from",
    "had", "has", "have", "how", "if", "in", "into", "is", "it", "its", "may", "might",
    "more", "most", "must", "neither", "no", "not", "of", "on", "only", "or", "other",
    "our", "provided", "see", "should", "since", "so", "some", "such", "text", "textbook",
    "than", "that", "the", "their", "them", "then", "there", "these", "they", "this",
    "those", "through", "to", "under", "until", "use", "used", "using", "via", "was",
    "were", "what", "when", "where", "whether", "which", "while", "who", "why", "will",
    "with", "would",
}

_GENERIC_MATH_WORDS: Set[str] = {
    "algorithm", "algorithms", "answer", "approach", "based", "case", "concept",
    "condition", "conditions", "context", "define", "defined", "definition", "described",
    "detail", "details", "difference", "differ", "differs", "equation", "example",
    "expected", "explain", "explains", "express", "expresses", "expressed", "fact",
    "facts", "figure", "follows", "following", "form", "formula", "function", "general",
    "given", "however", "implies", "indicate", "instead", "means", "method", "methods",
    "occur", "occurs", "otherwise", "part", "passage", "passages", "process", "property",
    "provided", "question", "reason", "reasons", "refer", "refers", "relation", "relationship",
    "requires", "result", "results", "role", "rule", "section", "shown", "shows", "similarly",
    "simply", "situation", "source", "sources", "specifically", "state", "stated", "states",
    "step", "steps", "summary", "system", "table", "term", "terms", "therefore", "thus",
    "time", "type", "types", "unlike", "update", "updates", "value", "values", "way",
    "whereas",
}

_NON_TOPIC_VERBS: Set[str] = {
    "according", "achieve", "achieved", "achieves", "actually", "ask", "asked",
    "calculate", "called", "compute", "computed", "computes", "consider", "corresponding",
    "cover", "covered", "covers", "depict", "depicted", "depicts", "derive", "derived",
    "describe", "describes", "determine", "determined", "discuss", "discussed", "discusses",
    "evaluate", "evaluated", "explain", "explained", "find", "give", "given", "gives",
    "identify", "illustrate", "illustrated", "illustrates", "include", "included",
    "includes", "known", "list", "mean", "meaning", "mention", "mentioned", "mentions",
    "name", "obtain", "obtained", "present", "presented", "presents", "probability",
    "provide", "provides", "refer", "referred", "represent", "represented", "represents",
    "require", "required", "say", "says", "show", "shown", "specify", "specified",
    "specifies", "stated", "summarize", "summarizes", "tell", "use", "using", "write",
}

_VERDICT_MAP: Dict[str, str] = {
    "keep": "keep",
    "ok": "keep",
    "valid": "keep",
    "supported": "keep",
    "no_change": "keep",
    "unchanged": "keep",
    "pass": "keep",
    "passed": "keep",
    "fixed": "fixed",
    "fix": "fixed",
    "revise": "fixed",
    "revised": "fixed",
    "repaired": "fixed",
    "repair": "fixed",
    "edit": "fixed",
    "edited": "fixed",
    "updated": "fixed",
    "abstain": "abstain",
    "abstained": "abstain",
    "unsupported": "abstain",
    "not_found": "abstain",
    "refuse": "abstain",
    "insufficient": "abstain",
}

_CONVERSATIONAL_PREAMBLE_RE = re.compile(
    r"^\s*(?:"
    r"(?:okay|sure|certainly|alright|of\s+course|yes)[,!.\s]+"
    r"(?=(?:here(?:'s|\s+is)|based\s+on|according\s+to|after\s+reviewing|upon\s+reviewing|"
    r"i\s+have\s+(?:revised|updated|corrected|verified)|(?:the\s+)?(?:revised|verified|corrected|final)\s+answer|\*\*))"
    r"|"
    r"(?:(?:okay|sure|certainly|alright)[,!.\s]+)?"
    r"here(?:'s|\s+is)\s+(?:a\s+|the\s+)?"
    r"(?:(?:concise|brief|detailed|revised|corrected|updated|verified|strictly\s+supported|final|clean|accurate|and)\s+)*"
    r"(?:breakdown|summary|explanation|overview|answer|response|version)"
    r"[^:\n.]*(?::\s*\n*|\.\s*\n+)"
    r"|"
    r"(?:(?:okay|sure|certainly|alright)[,!.\s]+)?"
    r"(?:based\s+on\s+(?:your\s+|the\s+)?(?:audit(?:\s+findings)?|provided\s+(?:textbook\s+)?(?:context|passages?|sources?|excerpts?)|retrieved\s+(?:context|passages?|sources?))"
    r"|according\s+to\s+(?:the\s+)?(?:provided|retrieved)\s+(?:textbook\s+)?(?:context|passages?|sources?|excerpts?)"
    r"|(?:after|upon)\s+reviewing\s+(?:the\s+)?(?:draft\s+answer|provided\s+context|audit(?:\s+findings)?|context)"
    r"|i\s+have\s+(?:revised|updated|corrected|verified)\s+the\s+(?:draft\s+)?answer)"
    r"(?:[^:\n.,]*\b(?:audit|revised|verified|corrected|updated|rules|adhering)\b[^:\n.]*(?::\s*\n*|\.\s*\n+)|[^:\n.,]*(?:,\s*|:\s*\n*))"
    r"|"
    r"(?:okay|sure|certainly)[,!.]\s*(?:\n+|$)"
    r")",
    re.IGNORECASE,
)

_ANSWER_LABEL_RE = re.compile(
    r"^\s*(?:\*{1,2}|_{1,2})?(?:Revised|Verified|Corrected|Updated|Final)\s+Answer\s*:?(?:\*{1,2}|_{1,2})?\s*:?\s*",
    re.IGNORECASE,
)

_BARE_CITE_LINE_RE = re.compile(
    r"^\s*\[S\d+\](?:\s*,\s*\[S\d+\])*\s*(?:\n+|$)",
)

_ECHOED_HEADER_RE = re.compile(
    r"(?:^|(?<=\s))\[S\d+\]\s+(?:Chapter\s+\d+|Section\b)[^\n|]*\|\s*(?:parent_section|text|figure|table|formula)\b\.?[ \t]*",
    re.IGNORECASE,
)

_TRAILING_NOTES_RE = re.compile(
    r"\n+---\s*\n+\*{0,2}(?:Notes(?:\s+on\s+(?:Changes|Revisions|Verification))?|Changes\s+(?:Made|and\s+Justification)|Justification|Verification\s+Notes)\b.*$"
    r"|\n+\*{1,2}Notes\s+on\s+(?:Changes|Revisions|Verification)[^*\n]*\*{0,2}:?.*$"
    r"|\n+This\s+(?:revised|verified|corrected|updated)\s+answer\s+(?:adheres|strictly\s+adheres|complies|follows|is\s+strictly\s+supported|utilizes\s+only|uses\s+only)\b.*$"
    r"|\n+Question:\s+.*$",
    re.IGNORECASE | re.DOTALL,
)

_WHICH_STATES_WRAPPER_RE = re.compile(
    r"^\s*(?:"
    r"(?:the\s+(?:draft\s+)?answer\s+is\s+(?:correct\s+and\s+)?(?:fully\s+|directly\s+|strictly\s+)?supported\s+by\s+"
    r"(?P<cite>\[S\d+\](?:\s*(?:,|and)\s*\[S\d+\])*|(?:the\s+)?(?:provided\s+|retrieved\s+)?(?:context|source|passage)\s*(?:\[S\d+\])?))"
    r"|"
    r"(?:the\s+)?(?:provided\s+|retrieved\s+)?(?:context|source|passage)\s*(?P<cite2>\[S\d+\])?"
    r")\s*(?:,\s*)?which\s+states\s*:\s*(?P<body>.+)$",
    re.IGNORECASE | re.DOTALL,
)

_STATUS_ONLY_RE = re.compile(
    r"^\s*(?:yes[,!.\s]+|no\s+changes[^.\n]*[.;]\s*)?"
    r"(?:the\s+(?:draft\s+|revised\s+|provided\s+)?answer|this\s+(?:draft\s+|revised\s+)?answer)\s+"
    r"(?:is|appears\s+to\s+be|remains)\s+"
    r"(?:(?:mostly|largely|fully|completely|strictly|directly|already|entirely|accurately)\s+)*"
    r"(?:correct|accurate|valid|supported|well[- ]supported|grounded|consistent|complete)\b",
    re.IGNORECASE,
)

_META_FOLLOWUP_RE = re.compile(
    r"^\s*(?:"
    r"it\s+(?:accurately|correctly|directly|concisely|clearly|properly|fully|explicitly)\s+"
    r"(?:answers|describes|explains|states|summarizes|captures|cites|reflects|follows|presents)\b"
    r"|(?:the\s+)?citations?\b.*\b(?:accurate|correct|valid|supported)\b"
    r"|(?:no\s+(?:changes|revisions?|edits?|further\s+changes)\s+(?:are|were)\s+(?:needed|necessary|required))"
    r"|(?:every\s+statement\s+is\s+(?:strictly\s+)?supported)"
    r")",
    re.IGNORECASE,
)

_ABSTAIN_HINT_RE = re.compile(
    r"(?:couldn(?:'|\u2019)?t\s+find|could\s+not\s+find|"
    r"(?:context|textbook|passage|passages|source|sources)\s+does\s+not\s+(?:contain|describe|specify|mention|cover|provide|discuss|address|explain)|"
    r"not\s+(?:stated|mentioned|described|covered|provided|found|discussed|explained)\s+in\s+(?:the\s+)?(?:retrieved|provided|textbook)|"
    r"missing\s+from\s+the\s+(?:retrieved|provided)\s+context)",
    re.IGNORECASE,
)

_REF_RE = re.compile(
    r"\b(?P<kind>Example|Section|Figure|Fig\.?|Table|Tab\.?|Equation|Eq\.?)\s*\(?(?P<num>\d+\.\d+)\)?",
    re.IGNORECASE,
)
_ACRONYM_RE = re.compile(r"\b([A-Z][A-Z0-9-]{2,})\b")


def _normalize_apostrophes(text: str) -> str:
    """Replace curly apostrophes with ASCII equivalents preserving character offsets."""
    return text.replace("\u2019", "'").replace("\u2018", "'")


def parse_verifier_json(raw_text: str) -> Optional[Dict[str, str]]:
    """
    Parse strict verifier JSON output (`verdict`, `fixed_answer`), stripping markdown
    fences if present and normalizing verdict aliases to `keep|fixed|abstain`.
    """
    if not raw_text or not isinstance(raw_text, str):
        return None
    cleaned = raw_text.strip()
    if not cleaned:
        return None

    candidates: List[str] = []
    if cleaned.startswith("```"):
        unfenced = re.sub(r"^```(?:json)?\s*", "", cleaned, count=1, flags=re.IGNORECASE)
        unfenced = re.sub(r"\s*```\s*$", "", unfenced, count=1).strip()
        candidates.append(unfenced)
    else:
        candidates.append(cleaned)

    for m in re.finditer(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.IGNORECASE | re.DOTALL):
        candidates.append(m.group(1).strip())

    first_brace = cleaned.find("{")
    last_brace = cleaned.rfind("}")
    if first_brace != -1 and last_brace > first_brace:
        candidates.append(cleaned[first_brace : last_brace + 1].strip())

    data: Optional[Dict[str, Any]] = None
    for cand in candidates:
        try:
            obj = json.loads(cand)
            if isinstance(obj, dict) and "verdict" in obj:
                data = obj
                break
        except Exception:
            continue

    if data is None:
        return None

    raw_verdict = data.get("verdict")
    if not isinstance(raw_verdict, str):
        return None
    norm_key = re.sub(r"[\s-]+", "_", raw_verdict.strip().lower())
    verdict = _VERDICT_MAP.get(norm_key)
    if verdict is None:
        return None

    raw_fixed = data.get("fixed_answer")
    if verdict == "fixed":
        if not isinstance(raw_fixed, str):
            return None
        fixed_answer = raw_fixed.strip()
    else:
        if raw_fixed is not None and not isinstance(raw_fixed, str):
            return None
        fixed_answer = (raw_fixed or "").strip()

    return {"verdict": verdict, "fixed_answer": fixed_answer}


def _unwrap_which_states(work: str) -> Tuple[str, bool]:
    """Strip 'The answer is supported by [S#] which states: \"...\"' wrappers."""
    norm = _normalize_apostrophes(work)
    m = _WHICH_STATES_WRAPPER_RE.match(norm)
    if not m:
        return work, False

    raw_body = work[m.start("body") : m.end("body")].strip()
    if (
        (raw_body.startswith("\u201c") and raw_body.endswith("\u201d"))
        or (raw_body.startswith('"') and raw_body.endswith('"'))
        or (raw_body.startswith("'") and raw_body.endswith("'"))
    ) and len(raw_body) >= 2:
        raw_body = raw_body[1:-1].strip()

    cite_raw = (m.group("cite") or m.group("cite2") or "").strip()
    cite_tags = re.findall(r"\[S\d+\]", cite_raw)
    if cite_tags and not re.search(r"\[S\d+\]", raw_body):
        raw_body = f"{raw_body} {' '.join(dict.fromkeys(cite_tags))}".strip()
    return raw_body, True


def _is_status_only_leak(text: str) -> bool:
    """Return True when text is solely a meta-endorsement without substantive answer content."""
    norm = _normalize_apostrophes(text).strip()
    if not norm or not _STATUS_ONLY_RE.match(norm):
        return False

    has_equation = bool(re.search(r"[=←∑∏]", norm))
    if has_equation:
        return False

    body_no_cites = re.sub(r"\[S\d+(?:\.\d+)?(?:\s*,\s*S\d+(?:\.\d+)?)*\]|\(S\d+(?:\s*,\s*S\d+)*\)", " ", norm)
    words = body_no_cites.split()
    sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", norm) if s.strip()]
    tail_sents = [
        s for s in sents[1:]
        if not re.fullmatch(r"(?:(?:context|source)\s*)?(?:\[S\d+(?:\.\d+)?\]|\(S\d+\)|and|\.)+", s, re.IGNORECASE)
    ]

    if not tail_sents:
        return True
    if all(_META_FOLLOWUP_RE.match(s) for s in tail_sents):
        return True
    return len(words) <= 35


def sanitize_answer(
    text: str,
    *,
    draft_fallback: Optional[str] = None,
) -> Tuple[str, Dict[str, Any]]:
    """
    Deterministically strip conversational/audit preambles, echoed context headers,
    bare citation lines, trailing meta blocks, quote wrappers, and status-only endorsements.

    Returns `(cleaned_text, metadata)`. When the response is empty or status-only and
    `draft_fallback` is non-empty, returns `(draft_fallback.strip(), metadata)` with
    `metadata["used_fallback"] = True`.
    """
    raw = (text or "").strip()
    if not raw:
        if draft_fallback and draft_fallback.strip():
            return draft_fallback.strip(), {
                "modified": True,
                "used_fallback": True,
                "status_only": False,
                "empty": True,
                "stripped": [],
            }
        return "", {
            "modified": False,
            "used_fallback": False,
            "status_only": False,
            "empty": True,
            "stripped": [],
        }

    work = raw
    stripped_tags: List[str] = []
    stripped_inline_preamble = False

    # 1. Strip trailing meta blocks first (may stack e.g. notes + adheres + question)
    for _ in range(4):
        norm = _normalize_apostrophes(work)
        m_trail = _TRAILING_NOTES_RE.search(norm)
        if not m_trail:
            break
        work = work[: m_trail.start()].strip()
        if "trailing_meta" not in stripped_tags:
            stripped_tags.append("trailing_meta")

    # 2. Iteratively strip leading preambles, headers, bare citations, and quote wrappers
    for _ in range(8):
        prev = work
        norm = _normalize_apostrophes(work)

        m_pre = _CONVERSATIONAL_PREAMBLE_RE.match(norm)
        if m_pre:
            matched_slice = norm[: m_pre.end()].strip()
            # Guard against stripping genuine single-paragraph cited prose ending in newline
            is_safe_strip = (
                matched_slice.endswith(":")
                or bool(re.search(r"\b(?:revised|verified|corrected|updated|audit|rules|provided\s+context|breakdown)\b", matched_slice, re.I))
                or not re.search(r"\[S\d+\]", matched_slice)
            )
            if is_safe_strip:
                if matched_slice.endswith(",") or (matched_slice.endswith(":") and "\n" not in work[: m_pre.end()]):
                    stripped_inline_preamble = True
                work = work[m_pre.end() :].lstrip()
                if "preamble" not in stripped_tags:
                    stripped_tags.append("preamble")
                continue

        m_lbl = _ANSWER_LABEL_RE.match(norm)
        if m_lbl:
            work = work[m_lbl.end() :].lstrip()
            if "answer_label" not in stripped_tags:
                stripped_tags.append("answer_label")
            continue

        m_bare = _BARE_CITE_LINE_RE.match(work)
        if m_bare:
            work = work[m_bare.end() :].lstrip()
            if "bare_citations" not in stripped_tags:
                stripped_tags.append("bare_citations")
            continue

        m_hdr = _ECHOED_HEADER_RE.match(work)
        if m_hdr:
            work = work[m_hdr.end() :].lstrip()
            if "echoed_header" not in stripped_tags:
                stripped_tags.append("echoed_header")
            continue

        unwrapped, did_unwrap = _unwrap_which_states(work)
        if did_unwrap:
            work = unwrapped
            if "which_states_wrapper" not in stripped_tags:
                stripped_tags.append("which_states_wrapper")
            continue

        if work == prev:
            break

    # 3. Strip any remaining echoed context headers anywhere in the text
    if _ECHOED_HEADER_RE.search(work):
        work = _ECHOED_HEADER_RE.sub("", work)
        work = re.sub(r"[ \t]+\.", ".", work)
        work = re.sub(r"[ \t]{2,}", " ", work)
        work = re.sub(r"\n{3,}", "\n\n", work).strip()
        if "echoed_header" not in stripped_tags:
            stripped_tags.append("echoed_header")

    work = work.strip()
    if stripped_inline_preamble and work and re.match(r"^[a-z]{2,}\b", work):
        work = work[0].upper() + work[1:]

    status_only = _is_status_only_leak(work)
    is_empty = not bool(work)

    if status_only or is_empty:
        if status_only and "status_only" not in stripped_tags:
            stripped_tags.append("status_only")
        if draft_fallback and draft_fallback.strip():
            fb = draft_fallback.strip()
            return fb, {
                "modified": fb != raw,
                "used_fallback": True,
                "status_only": status_only,
                "empty": is_empty,
                "stripped": stripped_tags,
            }
        return "", {
            "modified": True,
            "used_fallback": False,
            "status_only": status_only,
            "empty": True,
            "stripped": stripped_tags,
        }

    return work, {
        "modified": work != raw,
        "used_fallback": False,
        "status_only": False,
        "empty": False,
        "stripped": stripped_tags,
    }


def strip_robotic_preambles(text: str) -> str:
    """Remove boilerplate lead-ins like 'Here is a breakdown:' without altering factual claims."""
    if not text:
        return ""
    cleaned, _ = sanitize_answer(text)
    return cleaned or text.strip()


def _stem_token(tok: str) -> str:
    t = tok.lower()
    if len(t) <= 3:
        return t
    if t.endswith("ies") and len(t) > 4:
        return t[:-3] + "y"
    if t.endswith("ing") and len(t) > 5:
        return t[:-3]
    if t.endswith("ed") and len(t) > 4:
        return t[:-2]
    if t.endswith("es") and len(t) > 4:
        return t[:-2]
    if t.endswith("s") and not t.endswith("ss") and len(t) > 3:
        return t[:-1]
    return t


def _content_tokens(text: str) -> List[str]:
    clean = re.sub(r"\[S\d+(?:\s*,\s*S\d+)*\]", " ", text or "")
    toks = re.findall(r"[a-z0-9]+(?:\.[0-9]+)?", clean.lower())
    return [t for t in toks if t not in _STOPWORDS and (len(t) >= 3 or "." in t)]


def _initialism_in_text(acronym: str, normalized_text: str) -> bool:
    letters = re.sub(r"[^A-Z]", "", acronym)
    if len(letters) < 2:
        return False
    words = re.findall(r"[a-z]+", normalized_text)
    if len(words) < len(letters):
        return False
    target = letters.lower()
    initials = "".join(w[0] for w in words)
    return target in initials


def _normalize_ref_kind(raw_kind: str) -> str:
    k = raw_kind.lower().rstrip(".")
    if k == "fig":
        return "figure"
    if k == "tab":
        return "table"
    if k == "eq":
        return "equation"
    return k


def _has_body_for_ref(kind: str, num: str, source_records: List[Dict[str, Any]]) -> bool:
    """Return True if the numbered reference has real descriptive body text (not only an orphan trailing header)."""
    if kind in ("equation", "figure", "table"):
        pattern = re.compile(rf"(?:{kind}|\b{re.escape(num)}\b)", re.IGNORECASE)
        for s in source_records:
            txt = f"{s.get('header', '')}\n{s.get('text', '')}"
            if kind == "equation" and str((s.get("formula_info") or {}).get("equation_number") or "") == num:
                return True
            if kind == "figure" and num in str((s.get("figure_info") or {}).get("label") or "").lower():
                return True
            if kind == "table" and num in str((s.get("table_info") or {}).get("caption") or "").lower():
                return True
            if re.search(rf"\b{re.escape(num)}\b", txt) and pattern.search(txt):
                return True
        return False

    if kind == "section":
        sec_title_pat = re.compile(rf"^[\u2217_*\s]*{re.escape(num)}\b", re.IGNORECASE)
        sec_md_pat = re.compile(rf"(?:^|\n)#+\s*[\u2217_*\s]*{re.escape(num)}\b")
        sec_hdr_pat = re.compile(rf"\bSection\s+[\u2217_*\s]*{re.escape(num)}\b", re.IGNORECASE)
        for s in source_records:
            sec_no = str(s.get("section_no") or "").strip()
            sec_title = str(s.get("section_title") or "")
            header = str(s.get("header") or "")
            txt = str(s.get("text") or "")
            if sec_no == num or sec_title_pat.match(sec_title) or sec_md_pat.search(txt) or sec_hdr_pat.search(header):
                if len(txt.split()) >= 25:
                    return True
            for m in re.finditer(rf"\bSection\s+{re.escape(num)}\b", txt, re.IGNORECASE):
                if len(txt[m.end():].split()) >= 20:
                    return True
        return False

    # Example X.Y: reject orphan heading sitting at the very bottom of a chunk (<20 trailing words)
    pat = re.compile(rf"\bExample\s+{re.escape(num)}\b", re.IGNORECASE)
    for s in source_records:
        txt = str(s.get("text") or "")
        for m in pat.finditer(txt):
            trailing_words = len(txt[m.end():].split())
            leading_words = len(txt[:m.start()].split())
            # Body exists either after 'Example X.Y' heading or if referenced inside rich context
            if trailing_words >= 20 or leading_words >= 40 and trailing_words >= 8:
                return True
    return False


def _topic_keywords_for_ref(question: str, start: int, end: int, min_start: int = 0) -> List[str]:
    lo = max(min_start, start - 50)
    hi = min(len(question), end + 45)
    if min_start > 0:
        # When isolating distinct later sub-parts, split at conjunctions/clauses after min_start
        prefix_chunk = re.split(r"(?:[,;]|\band\b|\bvs\.?\b|\bwith\b)", question[lo:start], flags=re.IGNORECASE)[-1]
        window = prefix_chunk + question[start:hi]
    else:
        window = question[lo:hi]
    toks = [
        t for t in _content_tokens(window)
        if t not in _GENERIC_MATH_WORDS
        and t not in _NON_TOPIC_VERBS
        and not re.fullmatch(r"\d+(?:\.\d+)?", t)
    ]
    return toks[:4]


def _is_colocated_locator_pair(ref_matches: List[Tuple[str, str, int, int]], question: str) -> bool:
    """Return True when two refs name the same chapter locus (e.g. 'Figure 5.4, Section 5.3')."""
    if len(ref_matches) != 2:
        return False
    (k1, n1, _, e1), (k2, n2, s2, _) = ref_matches
    if k1 == k2 or (k1 != "section" and k2 != "section"):
        return False
    ch1 = n1.split(".", 1)[0]
    ch2 = n2.split(".", 1)[0]
    return ch1 == ch2 and len(question[e1:s2]) <= 20


def audit_generation(
    question: str,
    answer: str,
    source_records: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """
    Audit a draft RAG answer against retrieved source records.

    Triggers only on concrete risks:
      1. Explicit numbered/acronym target in question lacks body coverage in context without abstention note.
      2. Explicit numbered target IS covered in context, yet draft answer omitted both number & topic keywords.
      3. Draft sentence introduces out-of-context numbers, acronyms, or heavy novel domain claims.
    """
    if not answer or not source_records:
        return {
            "triggered": False,
            "reasons": [],
            "missing_from_context": [],
            "omitted_supported": [],
            "unsupported_claims": [],
        }

    ctx_full = "\n".join(
        f"{s.get('header', '')}\n{s.get('text', '')}"
        for s in source_records
    )
    ctx_low = ctx_full.lower()
    ctx_tokens = _content_tokens(ctx_full)
    ctx_stems = {_stem_token(t) for t in ctx_tokens}
    ctx_nums = set(re.findall(r"\b\d+(?:\.\d+)?\b", ctx_full))
    ctx_acronyms = set(_ACRONYM_RE.findall(ctx_full))

    ans_norm = _normalize_apostrophes(answer)
    ans_low = ans_norm.lower()
    ans_tokens = set(_content_tokens(ans_norm))
    ans_stems = {_stem_token(t) for t in ans_tokens}
    has_partial_abstain = bool(_ABSTAIN_HINT_RE.search(ans_norm))

    missing_from_context: List[str] = []
    omitted_supported: List[str] = []
    unsupported_claims: List[str] = []

    # 1. Explicit numbered references (Example/Section/Figure/Table/Equation X.Y)
    ref_matches: List[Tuple[str, str, int, int]] = []
    seen_refs: Set[str] = set()
    for m in _REF_RE.finditer(question):
        kind = _normalize_ref_kind(m.group("kind"))
        num = m.group("num")
        tag = f"{kind} {num}"
        if tag in seen_refs:
            continue
        seen_refs.add(tag)
        ref_matches.append((kind, num, m.start(), m.end()))

    has_distinct_multi_refs = len(ref_matches) >= 2 and not _is_colocated_locator_pair(ref_matches, question)
    is_multipart_q = (
        has_distinct_multi_refs
        or question.count("?") >= 2
        or bool(re.search(r"\b(?:and\s+(?:how|what|why|when|where|which)|also|as\s+well\s+as)\b", question, re.I))
    )
    has_cited_answer = bool(re.search(r"\[S\d+\]", ans_norm))
    is_concise_cited_or_math = (
        "=" in ans_norm or has_cited_answer
    ) and len(ans_tokens) <= 15

    for idx, (kind, num, start, end) in enumerate(ref_matches):
        tag = f"{kind} {num}"
        has_body = _has_body_for_ref(kind, num, source_records)
        if not has_body:
            if not has_partial_abstain:
                missing_from_context.append(tag)
        else:
            num_present = num in ans_norm
            prev_end = ref_matches[idx - 1][3] if (idx > 0 and has_distinct_multi_refs) else 0
            topic_kws = _topic_keywords_for_ref(question, start, end, min_start=prev_end)
            topic_present = any(_stem_token(kw) in ans_stems for kw in topic_kws)
            # Only flag supported-ref omission on true multi-part questions or skimpy/uncited answers
            # (avoid false triggers on co-located Figure/Section pairs or rich cited drafts)
            if not num_present and not topic_present:
                if is_multipart_q and len(topic_kws) >= 1:
                    omitted_supported.append(tag)
                elif len(topic_kws) >= 2 and not is_concise_cited_or_math and not has_cited_answer and len(ans_tokens) < 12:
                    omitted_supported.append(tag)

    # 2. Explicit >=3-char technical acronyms queried by user (e.g., PPO, PUCT, SARSA)
    for acr in dict.fromkeys(_ACRONYM_RE.findall(question)):
        if acr in {"THE", "AND", "FOR", "WHY", "HOW", "WHAT", "WHEN"}:
            continue
        if acr in ctx_acronyms or acr.lower() in ctx_low or _initialism_in_text(acr, ctx_low):
            continue
        if not has_partial_abstain and (acr in ans_norm or acr.lower() in ans_low):
            missing_from_context.append(acr)
        elif not has_partial_abstain and not seen_refs:
            # Query specifically asks about an absent >=3-letter acronym and draft answered anyway
            missing_from_context.append(acr)

    # 3. Novel claims check at sentence level
    ans_clean = re.sub(r"\[S\d+(?:\s*,\s*S\d+)*\]", " ", ans_norm)
    for raw_sent in re.split(r"(?<=[.!?])\s+|\n+", ans_clean):
        sent = raw_sent.strip()
        if not sent or _ABSTAIN_HINT_RE.search(sent):
            continue
        toks = _content_tokens(sent)
        if len(toks) < 6:
            continue

        novel_domain = [
            t for t in toks
            if t not in _GENERIC_MATH_WORDS
            and _stem_token(t) not in ctx_stems
            and t not in ctx_low
        ]
        # Novel multi-digit numbers / decimals (exclude standalone single digits)
        novel_nums = [
            nm for nm in re.findall(r"\b\d+(?:\.\d+)?\b", sent)
            if nm not in ctx_nums and (len(nm) >= 2 or "." in nm)
        ]
        # Novel >=3-char acronyms introduced in answer
        novel_acrs = [
            ac for ac in _ACRONYM_RE.findall(sent)
            if ac not in ctx_acronyms and ac.lower() not in ctx_low and not _initialism_in_text(ac, ctx_low)
        ]
        non_generic_count = max(1, sum(1 for t in toks if t not in _GENERIC_MATH_WORDS))
        novel_ratio = len(novel_domain) / non_generic_count

        if (len(novel_domain) >= 5 and novel_ratio >= 0.65) or novel_nums or novel_acrs:
            unsupported_claims.append(sent[:180])

    reasons: List[str] = []
    if missing_from_context:
        reasons.append(f"missing_from_context={missing_from_context}")
    if omitted_supported:
        reasons.append(f"omitted_supported={omitted_supported}")
    if unsupported_claims:
        reasons.append(f"unsupported_claims={len(unsupported_claims)}")

    return {
        "triggered": bool(reasons),
        "reasons": reasons,
        "missing_from_context": missing_from_context,
        "omitted_supported": omitted_supported,
        "unsupported_claims": unsupported_claims,
    }


def build_repair_prompt(
    question: str,
    context_text: str,
    draft_answer: str,
    audit: Dict[str, Any],
) -> str:
    """Construct a strict JSON verification-and-repair prompt for one selective pass."""
    notes: List[str] = []
    if audit.get("missing_from_context"):
        items = ", ".join(audit["missing_from_context"])
        notes.append(
            f"- Check whether [{items}] is actually explained in Context below (a title/heading alone is NOT an explanation). "
            "Do NOT guess or substitute details from another example or chapter; abstain or state explicitly if Context does not cover that part."
        )
    if audit.get("omitted_supported"):
        items = ", ".join(audit["omitted_supported"])
        notes.append(
            f"- The question also asked about [{items}], which appears in Context below. Include the supported answer concisely if present."
        )
    if audit.get("unsupported_claims"):
        notes.append(
            "- Remove or revise any claim, example detail, acronym, or number in the Draft Answer that is not explicitly supported by Context below. Do NOT preserve ungrounded facts from Draft Answer."
        )

    audit_block = "\n".join(notes) or "- Verify every sentence against Context below and remove any unsupported statement."
    return (
        "Verify the Draft Answer strictly against Context below and respond ONLY with a valid JSON object matching:\n"
        '{"verdict": "keep" | "fixed" | "abstain", "fixed_answer": "<string>"}\n\n'
        "JSON Verdict Rules:\n"
        '- Use "keep" with "fixed_answer": "" ONLY if every statement in Draft Answer is strictly supported by Context and answers the question accurately.\n'
        '- Use "abstain" with "fixed_answer": "I couldn\'t find this in the textbook." if Context does not answer the question (do NOT keep parametric/hallucinated facts from Draft Answer).\n'
        '- Use "fixed" with "fixed_answer" containing ONLY the clean final answer with [S#] citations (no conversational preambles, no echoed [S#] Chapter headers, no notes, and no repeated Question). '
        "If only part of the question is covered in Context, state only supported facts and explicitly note what Context omits.\n\n"
        f"Audit Findings:\n{audit_block}\n\n"
        f"Context:\n{context_text}\n\n"
        f"Question: {question}\n\n"
        f"Draft Answer:\n{draft_answer}\n\n"
        "JSON:"
    )
