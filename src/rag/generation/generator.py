"""
generator.py — LLM client initialization, query rewrite, context formatting, and citation guardrails.
"""

import re
from typing import Any, Dict, List, Optional, Tuple

from langchain_core.messages import AIMessage, HumanMessage
from langchain_ollama import ChatOllama

from src.rag.config import Config, load_config
from src.rag.generation.context_assembler import ContextAssembler
from src.rag.generation.prompts import ANSWER_PROMPT, REWRITE_PROMPT
from src.rag.generation.verifier import (
    _content_tokens,
    audit_generation,
    build_repair_prompt,
    parse_verifier_json,
    sanitize_answer,
)

_S_TAG_GROUP_RE = re.compile(
    r"([ \t]*)(?:"
    r"\[(?P<br_inner>\s*S\d+(?:\.\d+)?(?:\s*(?:,|;|&|\band\b)\s*S\d+(?:\.\d+)?)*\s*)\]"
    r"|"
    r"(?<![A-Za-z0-9_])\((?P<pa_inner>\s*S\d+(?:\.\d+)?(?:\s*(?:,|;|&|\band\b)\s*S\d+(?:\.\d+)?)*\s*)\)"
    r")"
)

_ABBREV_PROTECT_RE = re.compile(
    r"\b(Fig|Eq|Tab|Ex|Sec|pp|et al|s\.t|i\.e|e\.g|vs|Dr|Mr|Mrs|Ms|Prof)\.",
    re.IGNORECASE,
)

_REFUSAL_PHRASE_RE = re.compile(
    r"(?:"
    r"(?:i\s+)?couldn(?:'|\u2019)?t\s+find\b"
    r"|(?:i\s+)?could\s+not\s+find\b"
    r"|(?:the\s+)?(?:provided\s+|retrieved\s+|textbook\s+)?(?:context|textbook|passages?|sources?)\s+do(?:es)?\s+not\s+"
    r"(?:provide|contain|describe|specify|mention|cover|discuss|address|explain|include|state)\b"
    r"|there\s+is\s+no\s+(?:mention|information|discussion|explanation)\b"
    r"|(?:not|never)\s+(?:stated|mentioned|described|covered|provided|found|discussed|explained)\s+in\s+"
    r"(?:the\s+)?(?:retrieved|provided|textbook)\b"
    r"|missing\s+from\s+the\s+(?:retrieved|provided|textbook)\s+context\b"
    r"|no\s+information\s+(?:is\s+)?(?:provided|available|found|given)\s+(?:in\s+the\s+(?:context|textbook)|about)\b"
    r")",
    re.IGNORECASE,
)

_STARTS_WITH_REFUSAL_RE = re.compile(
    r"^\s*(?:"
    r"(?:i\s+)?couldn(?:'|\u2019)?t\s+find\b"
    r"|(?:i\s+)?could\s+not\s+find\b"
    r"|(?:the\s+)?(?:provided\s+|retrieved\s+|textbook\s+)?(?:context|textbook|passages?|sources?)\s+do(?:es)?\s+not\s+"
    r"(?:provide|contain|describe|specify|mention|cover|discuss|address|explain|include|state)\b"
    r"|there\s+is\s+no\s+(?:mention|information|discussion|explanation)\b"
    r"|no\s+information\s+(?:is\s+)?(?:provided|available|found|given)\b"
    r")",
    re.IGNORECASE,
)


def build_llm(config: Optional[Config | Dict[str, Any]] = None) -> ChatOllama:
    cfg = config or load_config()
    raw = cfg.raw if hasattr(cfg, "raw") else cfg
    kwargs: Dict[str, Any] = {
        "model": raw["LLM_MODEL"],
        "temperature": raw.get("TEMPERATURE", 0.0),
        "num_ctx": raw.get("NUM_CTX", 8192),
        "base_url": raw.get("OLLAMA_HOST", "http://localhost:11434"),
    }
    if raw.get("SEED") is not None:
        kwargs["seed"] = int(raw["SEED"])
    return ChatOllama(**kwargs)


def detect_scope(message: str) -> Tuple[Optional[int], Optional[int]]:
    """Return (chapter_no, page_no) from user message if explicitly scoped to printed chapter/page."""
    ch_m = re.search(r"\b(?:in\s+)?chapter\s+(\d{1,2})\b", message, re.IGNORECASE)
    # Do not confuse physical PDF page references ('page 84 of the PDF') with printed page numbers
    pg_m = re.search(
        r"\b(?<!pdf\s)(?:on\s+)?page\s+(\d{1,3})\b(?!\s+(?:of|in)\s+(?:the\s+)?pdf\b)",
        message,
        re.IGNORECASE,
    )
    chapter_no = int(ch_m.group(1)) if ch_m else None
    page_no = int(pg_m.group(1)) if pg_m else None
    return chapter_no, page_no


def rewrite_query(llm: ChatOllama, history: List[Tuple[str, str]], question: str, prompt_template: Optional[str] = None) -> str:
    """Rewrite follow-up question as standalone query using chat history."""
    if not history:
        return question

    tpl = prompt_template or REWRITE_PROMPT
    messages = [HumanMessage(content=tpl)]
    for user_msg, ai_msg in history[-3:]:
        messages.append(HumanMessage(content=user_msg))
        messages.append(AIMessage(content=ai_msg))
    messages.append(HumanMessage(content=question))

    response = llm.invoke(messages)
    rewritten = response.content.strip()
    return rewritten if rewritten else question


def format_context(results: List[Dict[str, Any]]) -> Tuple[str, List[Dict[str, Any]]]:
    """Build context string with [S1], [S2] source markers and extract source records."""
    context_parts = []
    source_records = []

    for i, r in enumerate(results, start=1):
        label = f"[S{i}]"
        chunk = r.get("chunk", {})
        meta = chunk.get("metadata", chunk)

        ch = meta.get("chapter_no")
        sec = meta.get("section_title")
        p_min = meta.get("min_page_no")
        p_max = meta.get("max_page_no")
        c_type = meta.get("chunk_type", r.get("type", "text"))

        ch_str = f"Chapter {ch}" if ch and ch != -1 else ""
        sec_str = f"Section {sec}" if sec else ""
        if p_min and p_max and p_min != -1 and p_max != -1:
            page_str = f"p. {p_min}" if p_min == p_max else f"pp. {p_min}-{p_max}"
        elif p_min and p_min != -1:
            page_str = f"p. {p_min}"
        else:
            page_str = ""

        header_parts = [p for p in [ch_str, sec_str, page_str] if p]
        header = ", ".join(header_parts)
        if header:
            header += f" | {c_type}"
        else:
            header = c_type

        text = r.get("text", chunk.get("text", "")).strip()
        context_parts.append(f"{label} {header}\n{text}")

        record = {
            "label": label,
            "header": header,
            "chunk_id": r.get("chunk_id", meta.get("chunk_id", "")),
            "parent_id": r.get("parent_id", meta.get("parent_id", "")),
            "chunk_type": c_type,
            "chapter_no": ch,
            "section_title": sec,
            "min_page_no": p_min,
            "max_page_no": p_max,
            "text": text,
            "role": r.get("role", "context"),
        }
        source_records.append(record)

    return "\n\n".join(context_parts), source_records


def format_sources(source_records: List[Dict[str, Any]]) -> str:
    """Format human-readable sources list."""
    lines = ["\nSources:"]
    for s in source_records:
        role_tag = " (cross-ref)" if s.get("role") == "linked" else ""
        lines.append(f"  {s['label']} {s['header']}{role_tag}")
    return "\n".join(lines)


def apply_citation_guardrail(answer: str, retrieved_meta: List[Dict[str, Any]], chunk_map: Optional[Dict[str, Any]] = None) -> str:
    """
    Validates and normalizes citations:
    - Verifies chapter/page claims against retrieved source metadata.
    - Validates compound [S1, S6], parenthetical (S1, S3) -> [S1, S3], and drops decimal [S7.2] tags.
    """
    valid_chapters = {m.get("chapter_no") for m in retrieved_meta if m.get("chapter_no") is not None and m.get("chapter_no") != -1}
    valid_pages = set()
    for m in retrieved_meta:
        p_min = m.get("min_page_no")
        p_max = m.get("max_page_no")
        if p_min and p_max and p_min != -1 and p_max != -1:
            valid_pages.update(range(p_min, p_max + 1))
        elif p_min and p_min != -1:
            valid_pages.add(p_min)

    # Validate bracketed citations like [Chapter X, p. Y]
    def check_cite(match: re.Match[str]) -> str:
        raw = match.group(0)
        ch_m = re.search(r"Chapter\s+(\d+)", raw, re.IGNORECASE)
        p_m = re.search(r"p(?:p)?\.\s*(\d+)", raw, re.IGNORECASE)
        if ch_m and int(ch_m.group(1)) not in valid_chapters:
            return ""
        if p_m and int(p_m.group(1)) not in valid_pages:
            return ""
        return raw

    guarded = re.sub(r"\[Chapter\s+\d+[^\]]*\]", check_cite, answer)

    # Validate & normalize [S#], [S1, S6], (S1, S3), and malformed [S7.2] tags
    n_sources = len(retrieved_meta or [])

    def check_source_group(match: re.Match[str]) -> str:
        lead_ws = match.group(1)
        inner = match.group("br_inner") if match.group("br_inner") is not None else match.group("pa_inner")
        valid_tags: List[str] = []
        for tok in re.findall(r"S(\d+(?:\.\d+)?)", inner):
            if "." in tok:
                continue
            idx = int(tok)
            if 1 <= idx <= n_sources:
                tag = f"S{idx}"
                if tag not in valid_tags:
                    valid_tags.append(tag)
        if not valid_tags:
            return ""
        return f"{lead_ws}[{', '.join(valid_tags)}]"

    guarded = _S_TAG_GROUP_RE.sub(check_source_group, guarded)
    guarded = re.sub(r"\s+([.,;:!?])", r"\1", guarded)
    return re.sub(r" {2,}", " ", guarded).strip()


def _split_clean_sentences(text: str) -> List[str]:
    """Split text into sentences while protecting textbook abbreviations and decimal numbers."""
    protected = _ABBREV_PROTECT_RE.sub(lambda m: f"{m.group(1)}\x00", text)
    protected = re.sub(r"(?<=\d)\.(?=\d)", "\x00", protected)
    return [
        s.replace("\x00", ".").strip()
        for s in re.split(r"(?<=[.!?])\s+|\n+", protected)
        if s.strip()
    ]


def is_full_abstention(answer: str) -> bool:
    """
    Return True ONLY when a sanitized answer represents a full abstention rather than
    a partial-abstention answer or a long essay containing a trailing refusal line.
    """
    norm = (answer or "").replace("\u2019", "'").replace("\u2018", "'").strip()
    if not norm:
        return True
    ref_m = _REFUSAL_PHRASE_RE.search(norm)
    if not ref_m:
        return False

    sents = _split_clean_sentences(norm)
    cite_m = re.search(r"\[S\d+\]", norm)
    has_cited_claims = bool(cite_m)
    if len(sents) <= 1:
        if cite_m and cite_m.start() < ref_m.start():
            return False
        if cite_m and len(norm[ref_m.end() : cite_m.start()].split()) >= 5:
            return False
        return True
    return bool(_STARTS_WITH_REFUSAL_RE.match(norm)) and not has_cited_claims


def _should_abstain_after_repair(
    question: str,
    candidate_answer: str,
    source_records: List[Dict[str, Any]],
    context_text: str,
) -> bool:
    """Abstain if post-repair audit still detects missing_from_context with zero grounded facts."""
    if is_full_abstention(candidate_answer):
        return False
    post_audit = audit_generation(question, candidate_answer, source_records)
    if not post_audit.get("missing_from_context"):
        return False
    clean_body = re.sub(r"\[S\d+(?:\s*,\s*S\d+)*\]", " ", candidate_answer)
    sents = _split_clean_sentences(clean_body)
    checked_sents = [s for s in sents if len(_content_tokens(s)) >= 6]
    if checked_sents:
        return len(post_audit.get("unsupported_claims", [])) >= len(checked_sents)
    ans_toks = set(_content_tokens(candidate_answer))
    ctx_toks = set(_content_tokens(context_text))
    return bool(ans_toks) and len(ans_toks & ctx_toks) == 0


class RAGGenerator:
    """End-to-end RAG answer generator."""
    def __init__(
        self,
        llm: Optional[ChatOllama] = None,
        config: Optional[Config] = None,
        context_assembler: Optional[ContextAssembler] = None,
    ):
        self.config = config or load_config()
        raw = self.config.raw if hasattr(self.config, "raw") else self.config
        self.llm = llm or build_llm(self.config)
        self.context_assembler = context_assembler or ContextAssembler(
            max_words=raw.get("MAX_CONTEXT_WORDS", 3600),
            max_tokens=int(raw.get("NUM_CTX", 8192) * 0.65),
            order_by=raw.get("CONTEXT_ORDER", "relevance"),
            max_parents=raw.get("MAX_PARENTS", 5),
        )

    def generate(
        self,
        question: str,
        retrieved_results: List[Dict[str, Any]],
        system_prompt: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Generate grounded answer with citations and abstention handling.

        Returns dict with:
          - question: original question
          - answer: citation-guarded answer
          - raw_answer: raw LLM response
          - context: formatted context string
          - sources: list of source record dicts
          - status: "success", "abstained", or "llm_error"
          - error: optional error string if LLM failed
        """
        # Handle empty retrieval
        if not retrieved_results:
            return {
                "question": question,
                "answer": "I couldn't find this in the textbook.",
                "raw_answer": "I couldn't find this in the textbook.",
                "context": "",
                "sources": [],
                "status": "abstained",
                "error": None,
            }

        assembled = self.context_assembler.assemble(retrieved_results)
        if not assembled.context_text.strip():
            return {
                "question": question,
                "answer": "I couldn't find this in the textbook.",
                "raw_answer": "I couldn't find this in the textbook.",
                "context": "",
                "sources": [],
                "status": "abstained",
                "error": None,
            }

        # Convert SourceRecord objects to dictionaries for consumers & tests
        source_records = [
            {
                "label": s.label,
                "header": s.header,
                "chunk_id": s.chunk_id,
                "parent_id": s.parent_id,
                "chunk_type": s.chunk_type,
                "chapter_no": s.chapter_no,
                "section_no": s.section_no,
                "section_title": s.section_title,
                "min_page_no": s.min_page_no,
                "max_page_no": s.max_page_no,
                "text": s.text,
                "role": s.role,
            }
            for s in assembled.sources
        ]

        raw = self.config.raw if hasattr(self.config, "raw") else self.config
        prompt_template = system_prompt or raw.get("ANSWER_PROMPT") or ANSWER_PROMPT
        prompt = prompt_template.format(context=assembled.context_text, question=question)

        try:
            response = self.llm.invoke([HumanMessage(content=prompt)])
            raw_answer = response.content.strip()

            # Sanitize initial draft
            draft_cleaned, _ = sanitize_answer(raw_answer)
            guarded_answer = apply_citation_guardrail(draft_cleaned, source_records) if draft_cleaned else ""
            if not guarded_answer:
                guarded_answer = "I couldn't find this in the textbook."

            abstained = is_full_abstention(guarded_answer)
            verifier_enabled = bool(raw.get("VERIFIER_ENABLED", False))
            max_repairs = int(raw.get("VERIFIER_MAX_REPAIRS", 1))
            verification_info: Dict[str, Any] = {"triggered": False, "reasons": [], "repaired": False}

            if verifier_enabled and max_repairs > 0 and not abstained:
                audit = audit_generation(question, guarded_answer, source_records)
                verification_info = {
                    "triggered": audit["triggered"],
                    "reasons": audit["reasons"],
                    "repaired": False,
                }
                if audit["triggered"]:
                    try:
                        repair_prompt = build_repair_prompt(
                            question=question,
                            context_text=assembled.context_text,
                            draft_answer=guarded_answer,
                            audit=audit,
                        )
                        # Use structured JSON output ONLY for real ChatOllama (keeps MagicMock intact)
                        repair_llm = self.llm.bind(format="json") if isinstance(self.llm, ChatOllama) else self.llm
                        repair_resp = repair_llm.invoke([HumanMessage(content=repair_prompt)])
                        repaired_raw = (repair_resp.content or "").strip()

                        if repaired_raw:
                            parsed = parse_verifier_json(repaired_raw)
                            candidate_text: Optional[str] = None
                            if parsed is not None:
                                verdict = parsed["verdict"]
                                if verdict == "abstain":
                                    raw_answer = repaired_raw
                                    guarded_answer = "I couldn't find this in the textbook."
                                    abstained = True
                                    verification_info["repaired"] = True
                                elif verdict == "fixed" and parsed["fixed_answer"]:
                                    candidate_text = parsed["fixed_answer"]
                                # verdict == "keep" preserves guarded_answer with repaired=False
                            elif not (
                                (repaired_raw.lstrip().startswith("{") or repaired_raw.lstrip().startswith("```"))
                                and '"verdict"' in repaired_raw.lstrip()[:160]
                            ):
                                candidate_text = repaired_raw

                            if candidate_text:
                                repaired_cleaned, rep_meta = sanitize_answer(candidate_text, draft_fallback=guarded_answer)
                                if not rep_meta.get("used_fallback") and not rep_meta.get("status_only") and repaired_cleaned:
                                    rep_guarded = apply_citation_guardrail(repaired_cleaned, source_records)
                                    if rep_guarded:
                                        draft_had_cites = bool(re.search(r"\[S\d+\]", guarded_answer))
                                        rep_has_cites = bool(re.search(r"\[S\d+\]", rep_guarded))
                                        only_omission = not audit.get("missing_from_context") and not audit.get("unsupported_claims")
                                        if draft_had_cites and not rep_has_cites and not is_full_abstention(rep_guarded) and only_omission:
                                            rep_guarded = ""
                                    if rep_guarded:
                                        raw_answer = repaired_raw
                                        if _should_abstain_after_repair(question, rep_guarded, source_records, assembled.context_text):
                                            guarded_answer = "I couldn't find this in the textbook."
                                            abstained = True
                                        else:
                                            guarded_answer = rep_guarded
                                            abstained = is_full_abstention(rep_guarded)
                                        verification_info["repaired"] = True
                    except Exception:
                        pass

            status = "abstained" if abstained else "success"

            return {
                "question": question,
                "answer": guarded_answer,
                "raw_answer": raw_answer,
                "context": assembled.context_text,
                "sources": source_records,
                "status": status,
                "error": None,
                "verification": verification_info,
            }
        except Exception as e:
            # Graceful fallback when Ollama is unavailable
            return {
                "question": question,
                "answer": "I couldn't find this in the textbook (LLM generation service unavailable).",
                "raw_answer": "",
                "context": assembled.context_text,
                "sources": source_records,
                "status": "llm_error",
                "error": str(e),
            }
