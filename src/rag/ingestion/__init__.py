"""
Ingestion package initialization.
"""

from src.rag.ingestion.cleaner import (
    clean_title,
    extract_chapters_from_printed_toc,
    get_chapters,
    page_citation_no,
    parse_figure_page_idx,
)
from src.rag.ingestion.loader import (
    detect_formula_regions,
    file_sha256,
    img_hash,
    process_pdf,
    render_region,
)
from src.rag.ingestion.math_repair import (
    repair_page_markdown,
    repair_inline_prose_artifacts,
    reconstruct_region_2d,
    decode_tex_span,
    parse_font_encoding_map,
)

__all__ = [
    "clean_title",
    "extract_chapters_from_printed_toc",
    "get_chapters",
    "page_citation_no",
    "parse_figure_page_idx",
    "file_sha256",
    "img_hash",
    "detect_formula_regions",
    "render_region",
    "process_pdf",
    "repair_page_markdown",
    "repair_inline_prose_artifacts",
    "reconstruct_region_2d",
    "decode_tex_span",
    "parse_font_encoding_map",
]

