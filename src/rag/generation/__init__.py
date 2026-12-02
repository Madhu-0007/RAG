"""
Generation package initialization.
"""

from src.rag.generation.generator import (
    RAGGenerator,
    apply_citation_guardrail,
    build_llm,
    detect_scope,
    format_context,
    format_sources,
    rewrite_query,
)
from src.rag.generation.prompts import (
    ANSWER_PROMPT,
    FIGURE_PROMPT,
    FORMULA_PROMPT,
    REWRITE_PROMPT,
    TABLE_SUMMARY_PROMPT,
)

__all__ = [
    "build_llm",
    "detect_scope",
    "rewrite_query",
    "format_context",
    "format_sources",
    "apply_citation_guardrail",
    "RAGGenerator",
    "REWRITE_PROMPT",
    "ANSWER_PROMPT",
    "FIGURE_PROMPT",
    "FORMULA_PROMPT",
    "TABLE_SUMMARY_PROMPT",
]
