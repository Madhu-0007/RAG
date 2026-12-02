"""
context_assembler.py — Dedicated context assembly component for RAG.

Responsibilities:
  - Deduplicate passages and prevent redundant text overlap.
  - Preserve parent-child relationships and metadata (chapter, section, pages).
  - Retain multimodal figure and formula/equation metadata.
  - Enforce configurable context token / word limits.
  - Order passages logically (relevance order or document order).
  - Preserve end-to-end traceability to original sources with [S1], [S2] markers.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple

from src.rag.chunking.parent_child import clean_passage_text


def estimate_tokens(text: str) -> int:
    """Estimate LLM token count for prose and dense math/tables (~5 chars/tok lower bound)."""
    if not text:
        return 0
    words = len(text.split())
    return max(int(words * 1.35), len(text) // 5)


@dataclass
class SourceRecord:
    label: str
    header: str
    chunk_id: str
    parent_id: Optional[str]
    chunk_type: str
    chapter_no: Optional[int]
    section_no: Optional[str]
    section_title: Optional[str]
    min_page_no: Optional[int]
    max_page_no: Optional[int]
    text: str
    role: str = "context"
    figure_info: Optional[Dict[str, Any]] = None
    formula_info: Optional[Dict[str, Any]] = None


@dataclass
class AssembledContext:
    context_text: str
    sources: List[SourceRecord]
    total_words: int
    estimated_tokens: int
    is_truncated: bool
    unique_parents_count: int
    figures_included: List[Dict[str, Any]] = field(default_factory=list)
    formulas_included: List[Dict[str, Any]] = field(default_factory=list)


class ContextAssembler:
    """
    Assembles retrieved chunks or parent sections into a clean, deduplicated,
    token-budget-enforced context string with traceable citation markers.
    """

    def __init__(
        self,
        max_words: int = 2500,
        max_tokens: int = 3200,
        order_by: str = "relevance",  # "relevance" or "document"
        max_parents: Optional[int] = None,
    ):
        self.max_words = max_words
        self.max_tokens = max_tokens
        self.order_by = order_by
        self.max_parents = max_parents

    def assemble(self, retrieved_results: List[Dict[str, Any]]) -> AssembledContext:
        """Assemble retrieved results into structured context."""
        if not retrieved_results:
            return AssembledContext(
                context_text="",
                sources=[],
                total_words=0,
                estimated_tokens=0,
                is_truncated=False,
                unique_parents_count=0,
            )

        # 1. Clean, extract metadata, and deduplicate
        seen_parent_ids: Set[str] = set()
        seen_text_hashes: Set[str] = set()
        processed_items: List[Tuple[Dict[str, Any], SourceRecord]] = []

        for item in retrieved_results:
            chunk = item.get("chunk", item)
            if not isinstance(chunk, dict):
                chunk = {}
            metadata = chunk.get("metadata", {})
            if not isinstance(metadata, dict):
                metadata = {}
            meta = {**chunk, **metadata}

            pid = item.get("parent_id") or chunk.get("parent_id") or meta.get("parent_id")
            pid_str = str(pid) if pid is not None and pid != "" else None
            cid = item.get("chunk_id") or chunk.get("chunk_id") or meta.get("chunk_id")
            cid_str = str(cid) if cid is not None else ""
            c_type = meta.get("chunk_type") or item.get("type", "text")
            role = item.get("role", "context")

            # Extract raw text and clean page markers, image paths, and HTML comment/break artifacts
            raw_text = item.get("text") or chunk.get("text", "")
            clean_text = clean_passage_text(raw_text)
            if not clean_text:
                continue

            # Track parent_section IDs separately so prior child chunks never block their parent section
            if c_type == "parent_section" and pid_str and pid_str in seen_parent_ids:
                continue

            # Deduplicate by full normalized text hash (prevents shared-prefix collisions)
            norm_text = re.sub(r"\s+", " ", clean_text).strip().lower()
            text_hash = hashlib.sha256(norm_text.encode("utf-8")).hexdigest()
            if text_hash in seen_text_hashes:
                continue

            seen_text_hashes.add(text_hash)
            if c_type == "parent_section" and pid_str:
                seen_parent_ids.add(pid_str)

            # Metadata fields
            ch = meta.get("chapter_no")
            sec_no = meta.get("section_no")
            raw_sec_title = meta.get("section_title")
            sec_title = re.sub(r"[*_]+", "", str(raw_sec_title)).strip() if raw_sec_title else raw_sec_title
            p_min = meta.get("min_page_no") if meta.get("min_page_no") is not None else meta.get("page_start")
            p_max = meta.get("max_page_no") if meta.get("max_page_no") is not None else meta.get("page_end")

            fig_info = meta.get("figure_info")
            form_info = meta.get("formula_info")

            # Format source header string
            ch_str = f"Chapter {ch}" if ch is not None and ch != -1 else ""
            sec_str = ""
            if sec_no and sec_title:
                sec_str = f"Section {sec_no} ({sec_title})"
            elif sec_title:
                sec_str = f"Section: {sec_title}"
            elif sec_no:
                sec_str = f"Section {sec_no}"

            if p_min is not None and p_max is not None and p_min != -1 and p_max != -1:
                page_str = f"p. {p_min}" if p_min == p_max else f"pp. {p_min}-{p_max}"
            elif p_min is not None and p_min != -1:
                page_str = f"p. {p_min}"
            else:
                page_str = ""

            header_parts = [p for p in [ch_str, sec_str, page_str] if p]
            header = ", ".join(header_parts)
            if header:
                header += f" | {c_type}"
            else:
                header = c_type

            # Create preliminary record (label assigned after ordering)
            source_rec = SourceRecord(
                label="",
                header=header,
                chunk_id=cid_str,
                parent_id=pid_str,
                chunk_type=c_type,
                chapter_no=ch,
                section_no=str(sec_no) if sec_no else None,
                section_title=str(sec_title) if sec_title else None,
                min_page_no=p_min,
                max_page_no=p_max,
                text=clean_text,
                role=role,
                figure_info=fig_info,
                formula_info=form_info,
            )
            processed_items.append((item, source_rec))

        # 2. Sort according to ordering policy
        if self.order_by == "document":
            def doc_key(pair):
                _, s = pair
                ch_key = s.chapter_no if s.chapter_no is not None else 999
                pg_key = s.min_page_no if s.min_page_no is not None else 9999
                return (ch_key, pg_key)
            processed_items.sort(key=doc_key)
        # else "relevance" keeps original arrival order

        # 3. Budget enforcement and assembly
        context_parts: List[str] = []
        final_sources: List[SourceRecord] = []
        included_parent_keys: Set[str] = set()
        figures: List[Dict[str, Any]] = []
        formulas: List[Dict[str, Any]] = []
        total_words = 0
        total_tokens = 0
        is_truncated = False

        for idx, (_, rec) in enumerate(processed_items, start=1):
            parent_key = rec.parent_id if rec.parent_id else f"__item_{idx}"
            if (
                self.max_parents is not None
                and parent_key not in included_parent_keys
                and len(included_parent_keys) >= self.max_parents
            ):
                is_truncated = True
                continue

            label = f"[S{len(final_sources) + 1}]"

            # Build passage block before budget check so header and extra lines are tokenized
            extra_lines = []
            if rec.chunk_type == "figure" and rec.figure_info:
                lbl = rec.figure_info.get("label", "")
                cap = rec.figure_info.get("caption", "")
                if lbl or cap:
                    extra_lines.append(f"Figure Info: {lbl} - {cap}".strip())
            elif rec.chunk_type == "formula" and rec.formula_info:
                eq_no = rec.formula_info.get("equation_number", "")
                if eq_no:
                    extra_lines.append(f"Equation Number: ({eq_no})")

            passage_header = f"{label} {rec.header}"
            if extra_lines:
                passage_text = f"{passage_header}\n" + "\n".join(extra_lines) + f"\n{rec.text}"
            else:
                passage_text = f"{passage_header}\n{rec.text}"

            body_words = len(rec.text.split())
            est_tokens = estimate_tokens(passage_text)

            # Check body word and full-passage token budget
            if context_parts and (
                total_words + body_words > self.max_words
                or total_tokens + est_tokens > self.max_tokens
            ):
                is_truncated = True
                break

            rec.label = label
            total_words += body_words
            total_tokens += est_tokens
            included_parent_keys.add(parent_key)

            if rec.figure_info:
                figures.append(rec.figure_info)
            if rec.formula_info:
                formulas.append(rec.formula_info)

            context_parts.append(passage_text)
            final_sources.append(rec)

        full_context = "\n\n".join(context_parts)
        unique_parents = len({s.parent_id for s in final_sources if s.parent_id})

        return AssembledContext(
            context_text=full_context,
            sources=final_sources,
            total_words=total_words,
            estimated_tokens=total_tokens,
            is_truncated=is_truncated,
            unique_parents_count=unique_parents,
            figures_included=figures,
            formulas_included=formulas,
        )
