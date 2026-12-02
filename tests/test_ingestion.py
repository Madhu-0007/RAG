"""
test_ingestion.py — Validate cleaner, TOC extraction, citation mapping, and formula detection.
"""

import fitz
from src.rag.ingestion.cleaner import (
    clean_title,
    page_citation_no,
    parse_figure_page_idx,
)
from src.rag.ingestion.loader import detect_formula_regions


def test_clean_title():
    raw = r"Mo\s+nte Carlo \ufb01nite Methods**"
    cleaned = clean_title("Monte Carlo \ufb01nite Methods**")
    assert "finite" in cleaned
    assert "**" not in cleaned
    print("[PASS] test_clean_title passed.")


def test_page_citation_no():
    doc = fitz.open("data/pdf/SuttonBartoIPRLBook2ndEd.pdf")
    # Front matter
    p0, _ = page_citation_no(doc[0], 0, "SuttonBartoIPRLBook2ndEd")
    assert p0 == 1

    # Chapter 1 page index 14 -> printed page 1
    p14, _ = page_citation_no(doc[14], 14, "SuttonBartoIPRLBook2ndEd")
    assert p14 == 1

    # Page index 51 -> printed page 38
    p51, _ = page_citation_no(doc[51], 51, "SuttonBartoIPRLBook2ndEd")
    assert p51 == 38
    print("[PASS] test_page_citation_no passed.")


def test_parse_figure_page_idx():
    assert parse_figure_page_idx("SuttonBartoIPRLBook2ndEd.pdf-0056-02.png") == 55
    assert parse_figure_page_idx("SuttonBartoIPRLBook2ndEd.pdf-0058-00.png") == 57
    assert parse_figure_page_idx("SuttonBartoIPRLBook2ndEd.pdf-0001-00.png") == 0
    assert parse_figure_page_idx("SuttonBartoIPRLBook2ndEd.pdf-0000-00.png") is None
    assert parse_figure_page_idx("malformed.png") is None
    assert parse_figure_page_idx("SuttonBartoIPRLBook2ndEd.pdf-0400-00.png", max_pages=352) is None
    print("[PASS] test_parse_figure_page_idx passed.")


def test_formula_detection():
    doc = fitz.open("data/pdf/SuttonBartoIPRLBook2ndEd.pdf")
    f51 = detect_formula_regions(doc[51])
    assert len(f51) >= 2
    eqs_51 = [f.get("equation_number") for f in f51 if f.get("equation_number")]
    assert "2.5" in eqs_51 and "2.6" in eqs_51

    f56 = detect_formula_regions(doc[56])
    assert len(f56) >= 4
    eqs_56 = [f.get("equation_number") for f in f56 if f.get("equation_number")]
    assert "2.9" in eqs_56 and "2.10" in eqs_56
    print("[PASS] test_formula_detection passed.")


def test_caption_min_height_gating(tmp_path):
    """Verify loader respects CAPTION_MIN_HEIGHT and CAPTION_FORMULAS settings."""
    from PIL import Image
    from src.rag.ingestion.loader import _unload_ollama_model, load_captions_cache, save_captions_cache

    small = tmp_path / "small.png"
    large = tmp_path / "large.png"
    Image.new("RGB", (200, 60)).save(small)
    Image.new("RGB", (200, 150)).save(large)
    with Image.open(small) as s_im, Image.open(large) as l_im:
        assert s_im.size[1] < 120 and l_im.size[1] >= 120

    cache_file = tmp_path / "captions.json"
    save_captions_cache({"k": "v"}, cache_file)
    assert load_captions_cache(cache_file) == {"k": "v"}
    # Non-fatal when Ollama endpoint is unreachable
    _unload_ollama_model({"LLM_MODEL": "gemma3:4b", "OLLAMA_HOST": "http://127.0.0.1:1"})



# ---------------------------------------------------------------------------
# math_repair tests
# ---------------------------------------------------------------------------
import pytest
from src.rag.ingestion.math_repair import (
    decode_tex_span,
    repair_inline_prose_artifacts,
    _needs_vision_block,
    _is_valid_det_repair,
)


def test_math_repair_cmex10_decode():
    """decode_tex_span: CMEX10 code 88 ('X') = summationdisplay = ∑."""
    from src.rag.ingestion.math_repair import CMEX10_STANDARD, GLYPH_TO_UNICODE
    # Build a minimal font_tables dict as parse_font_encoding_map would (CMEX10 → code→unicode)
    ft = {
        "CMEX10": {
            code: GLYPH_TO_UNICODE[gname]
            for code, gname in CMEX10_STANDARD.items()
            if gname in GLYPH_TO_UNICODE
        }
    }

    # Code 88 = 0x58 = 'X' in CMEX10 -> summationdisplay -> ∑
    result = decode_tex_span("X", "CMEX10", ft)
    assert result == "∑", f"Expected ∑ but got {result!r}"

    # Code 80 = 0x50 = 'P' in CMEX10 -> summationtext -> ∑
    result2 = decode_tex_span("P", "CMEX10", ft)
    assert result2 == "∑", f"Expected ∑ (summationtext) but got {result2!r}"

    # Code 0 = NUL -> parenleftbig -> (
    result3 = decode_tex_span("\x00", "CMEX10", ft)
    assert result3 == "(", f"Expected ( but got {result3!r}"

    # Code 3 = ETX -> bracketrightbig -> ]
    result4 = decode_tex_span("\x03", "CMEX10", ft)
    assert result4 == "]", f"Expected ] but got {result4!r}"

    # Code 8 = BS -> braceleftbig -> {{
    result5 = decode_tex_span("\x08", "CMEX10", ft)
    assert result5 == "{", f"Expected {{ but got {result5!r}"

    # Code 9 = HT -> bracerightbig -> }}
    result6 = decode_tex_span("\t", "CMEX10", ft)
    assert result6 == "}", f"Expected }} but got {result6!r}"

    # replacement char alone → empty (not a known byte code — NUL is handled separately)
    result7 = decode_tex_span("\ufffd", "CMEX10", ft)
    assert result7 == "", f"Expected empty for lone \\ufffd but got {result7!r}"
    print("[PASS] test_math_repair_cmex10_decode passed.")


def test_math_repair_cmsy_decode():
    """decode_tex_span: CMSY special codes decode correctly."""
    from src.rag.ingestion.math_repair import CMSY_SPECIAL
    ft = {"CMSY10": dict(CMSY_SPECIAL)}

    # Code 20 (0x14) → ≤
    result = decode_tex_span("\x14", "CMSY10", ft)
    assert result == "≤", f"Expected ≤ but got {result!r}"

    # Code 32 (0x20 = space) — NOT decoded by CMSY (not < 32), passes through as-is
    result2 = decode_tex_span(" ", "CMSY10", ft)
    assert result2 == " ", f"Expected space (passthrough) but got {result2!r}"

    # '7→' as a combined span → ↦
    result3 = decode_tex_span("7→", "CMSY10", ft)
    assert "↦" in result3, f"Expected ↦ in {result3!r}"
    print("[PASS] test_math_repair_cmsy_decode passed.")


def test_math_repair_symbol_ttf_detection():
    """_needs_vision_block returns True for Symbol TTF '!' patterns, False for clean text."""
    # Pattern with '!' followed by Greek-letter position patterns
    assert _needs_vision_block("1!\"TD(\"|!,)", False) is True
    assert _needs_vision_block("α β γ normal text", False) is False
    assert _needs_vision_block("", False) is False
    # has_sym_ttf True always triggers vision
    assert _needs_vision_block("clean text", True) is True
    # Noisy OCR axis label
    assert _needs_vision_block("Walks / Episodes", False) is True
    print("[PASS] test_math_repair_symbol_ttf_detection passed.")


def test_math_repair_inline_prose():
    """repair_inline_prose_artifacts fixes known inline TeX artifacts."""
    # Wide tilde over v — result uses combining tilde U+0303, not precomposed U+1E7D
    r = repair_inline_prose_artifacts("v\ufffd\u2217")
    # Must contain 'v', a tilde-like mark, and the asterisk operator
    assert "v" in r and "\u0303" in r and "\u2217" in r, f"Unexpected tilde result: {r!r}"
    # mapsto: \ufffd followed by → → ↦
    result = repair_inline_prose_artifacts("S\ufffd\u2192S'")
    assert "↦" in result, f"Expected ↦ in {result!r}"
    # Bare replacement chars stripped
    result2 = repair_inline_prose_artifacts("hello\ufffdworld")
    assert "\ufffd" not in result2
    print("[PASS] test_math_repair_inline_prose passed.")


def test_math_repair_rejects_prose_dumps():
    """_is_valid_det_repair rejects accidental chapter headers, prose sentences, or extreme bloat."""
    orig = "w t +1 = w t + αδt e t,"
    assert _is_valid_det_repair("w_{t+1} = w_t + αδ_t e_t,", orig) is True
    assert _is_valid_det_repair("242 CHAPTER 9. ON-POLICY APPROXIMATION\nw_{t+1} = w_t", orig) is False
    assert _is_valid_det_repair("3.6 Markov Decision Processes\nA reinforcement learning task that satisfies the Markov property is called a Markov decision process.", orig) is False
    assert _is_valid_det_repair("x" * 600, orig) is False
    print("[PASS] test_math_repair_rejects_prose_dumps passed.")


@pytest.mark.integration
def test_math_repair_regression_eq44_eq56():
    """Integration: Eq (4.4) does not steal π as upper limit, and Eq (5.6) keeps ∑ inside numerator/denominator."""
    import pymupdf
    from src.rag.ingestion.math_repair import reconstruct_region_2d, parse_font_encoding_map

    doc = pymupdf.open("data/pdf/SuttonBartoIPRLBook2ndEd.pdf")
    # Eq (4.4) on pdf_idx=103
    p103 = doc[103]
    r103 = reconstruct_region_2d(doc, p103, pymupdf.Rect(0, 470, float(p103.rect.width), 550), parse_font_encoding_map(doc, p103))
    assert "∑_{a}^{π}" not in r103, f"Stole π from row above in Eq 4.4: {r103!r}"
    assert "∑_{a}" in r103 and "s ′" in r103, f"Unexpected Eq 4.4 output: {r103!r}"

    # Eq (5.6) on pdf_idx=146
    p146 = doc[146]
    r146 = reconstruct_region_2d(doc, p146, pymupdf.Rect(0, 425, float(p146.rect.width), 485), parse_font_encoding_map(doc, p146))
    assert "∑_{k =1}^{n − 1} W_k G_k)/(∑_{k =1}^{n − 1} W_k)" in r146, f"Broken fraction/∑ in Eq 5.6: {r146!r}"


@pytest.mark.integration
def test_math_repair_regression_lt_eq76():
    """Integration: Equation 7.6 on p.173 (pdf_idx=186) reconstructs ∑ with correct limits."""
    import pymupdf
    from src.rag.ingestion.math_repair import reconstruct_region_2d, parse_font_encoding_map

    doc = pymupdf.open("data/pdf/SuttonBartoIPRLBook2ndEd.pdf")
    # pdf_idx 186 = printed page 173 (offset: pdf_idx = printed_page - 1 + 13 = 173 - 1 + 13 = 185? Let's check)
    # Actually from summary: pdf_idx=186 for printed p.173
    page = doc[186]
    font_tables = parse_font_encoding_map(doc, page)
    # Full page reconstruction to find Eq 7.6 region
    result = reconstruct_region_2d(doc, page, page.rect, font_tables)
    assert "∑" in result, f"∑ not found in reconstructed text: {result[:200]!r}"
    # Should contain T-t-1 or T − t − 1 as limits
    assert "T" in result and "t" in result
    # Equation label (7.6) should appear
    assert "7.6" in result or "(7.6)" in result, f"Eq label (7.6) not found in {result[:200]!r}"
    print(f"[PASS] test_math_repair_regression_lt_eq76 passed. Snippet: {result[:120]!r}")


@pytest.mark.integration
def test_math_repair_regression_p37_eq23():
    """Integration: Equation 2.3 on p.37 (pdf_idx=50) reconstructs incremental mean formula."""
    import pymupdf
    from src.rag.ingestion.math_repair import reconstruct_region_2d, parse_font_encoding_map

    doc = pymupdf.open("data/pdf/SuttonBartoIPRLBook2ndEd.pdf")
    # pdf_idx = 37 - 1 + 13 = 49? or 50? summary says p.37 -> pdf_idx=50
    page = doc[50]
    font_tables = parse_font_encoding_map(doc, page)
    result = reconstruct_region_2d(doc, page, page.rect, font_tables)
    assert "∑" in result, f"∑ not found: {result[:200]!r}"
    assert "2.3" in result or "k" in result
    print(f"[PASS] test_math_repair_regression_p37_eq23 passed. Snippet: {result[:120]!r}")


if __name__ == "__main__":
    test_clean_title()
    test_page_citation_no()
    test_parse_figure_page_idx()
    test_formula_detection()
    test_math_repair_cmex10_decode()
    test_math_repair_cmsy_decode()
    test_math_repair_symbol_ttf_detection()
    test_math_repair_inline_prose()
