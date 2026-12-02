"""
test_page_metadata.py — Comprehensive regression test suite for page metadata pipeline.

Covers:
1. Page marker parsing.
2. Multiple page markers.
3. Printed page versus PDF index distinction.
4. Correct chapter assignment using PDF index (printed=89, pdf=102 -> Chapter 4).
5. Marker preservation through section parsing.
6. Parent metadata propagation.
7. Child metadata propagation.
8. Table, figure, and formula metadata.
9. Missing markers without fabricated page values.
10. Retrieval page filtering.
"""

from src.rag.chunking.parent_child import (
    build_parents,
    chapter_for_page,
    expand_to_parents,
    page_range_from_content,
    parse_sections,
)
from src.rag.chunking.strategies import (
    build_figure_chunks,
    build_formula_chunks,
    build_table_chunks,
    make_base,
)


# 1. Page marker parsing
def test_1_page_marker_parsing():
    content = "Test <!--page:89:pdf102--> content"
    min_p, max_p, min_pdf, max_pdf = page_range_from_content(content)
    assert min_p == 89
    assert max_p == 89
    assert min_pdf == 102
    assert max_pdf == 102
    print("[PASS] test_1_page_marker_parsing")


# 2. Multiple page markers
def test_2_multiple_page_markers():
    content = "Start <!--page:10:pdf23--> middle content <!--page:12:pdf25--> end"
    min_p, max_p, min_pdf, max_pdf = page_range_from_content(content)
    assert min_p == 10
    assert max_p == 12
    assert min_pdf == 23
    assert max_pdf == 25
    print("[PASS] test_2_multiple_page_markers")


# 3. Printed page versus PDF index distinction
def test_3_printed_page_vs_pdf_index_distinction():
    # In Sutton & Barto, printed page 1 corresponds to PDF index 14
    marker = "<!--page:1:pdf14-->"
    min_p, max_p, min_pdf, max_pdf = page_range_from_content(marker)
    assert min_p == 1
    assert min_pdf == 14
    assert min_p != min_pdf, "Printed page number and physical PDF index must remain distinct coordinate systems"
    print("[PASS] test_3_printed_page_vs_pdf_index_distinction")


# 4. Correct chapter assignment using PDF index
def test_4_chapter_assignment_using_pdf_index():
    # Chapter 4 starts at physical PDF index 102, while printed page is 89
    chapters = [
        {"no": 3, "title": "Finite Markov Decision Processes", "start_page": 60, "end_page": 101},
        {"no": 4, "title": "Dynamic Programming", "start_page": 102, "end_page": 140},
    ]

    printed_p = 89
    pdf_idx = 102

    # Using printed_p (89) in physical PDF index bounds would match Chapter 3 (60 <= 89 <= 101) - which is WRONG!
    # Using pdf_idx (102) correctly matches Chapter 4 (102 <= 102 <= 140)!
    ch = chapter_for_page(pdf_idx, chapters)
    assert ch is not None
    assert ch["no"] == 4, f"Expected Chapter 4 for PDF index 102, got Chapter {ch['no']}"
    assert ch["title"] == "Dynamic Programming"
    print("[PASS] test_4_chapter_assignment_using_pdf_index")


# 5. Marker preservation through section parsing
def test_5_marker_preservation_through_section_parsing():
    text = (
        "<!--page:1:pdf14-->\n"
        "## Chapter 1: The Reinforcement Learning Problem\n\n"
        "Introduction paragraph.\n\n"
        "<!--page:17:pdf16-->\n"
        "### 1.1 Reinforcement Learning\n"
        "Reinforcement learning is like many topics with names ending in -ing..."
    )

    sections = parse_sections(text)
    assert len(sections) == 2

    # Section 1.1 must retain its marker and correct page metadata
    sec_1_1 = next(s for s in sections if "1.1" in s["heading"])
    assert "<!--page:17:pdf16-->" in sec_1_1["content"]
    assert sec_1_1["min_page_no"] == 17
    assert sec_1_1["max_page_no"] == 17
    assert sec_1_1["min_pdf_idx"] == 16
    assert sec_1_1["max_pdf_idx"] == 16
    print("[PASS] test_5_marker_preservation_through_section_parsing")


# 6. Parent metadata propagation
def test_6_parent_metadata_propagation():
    sections = [
        {
            "heading": "1.1 Reinforcement Learning",
            "level": 3,
            "section_title": "1.1 Reinforcement Learning",
            "headings_hierarchy": ["Chapter 1", "1.1 Reinforcement Learning"],
            "content": "<!--page:17:pdf16-->\n### 1.1 Reinforcement Learning\nDetailed discussion of RL.",
            "min_page_no": 17,
            "max_page_no": 17,
            "min_pdf_idx": 16,
            "max_pdf_idx": 16,
        }
    ]
    chapters = [{"no": 1, "chapter_title": "Introduction", "start_page": 14, "end_page": 40}]
    config = {"PARENT_CHUNK_WORDS": 700, "PARENT_MIN_WORDS": 5}

    parents = build_parents(sections, chapters, "test_slug", config)
    assert len(parents) == 1
    p = parents[0]

    assert p["chapter_no"] == 1
    assert p["section_title"] == "1.1 Reinforcement Learning"
    assert p["min_page_no"] == 17
    assert p["max_page_no"] == 17
    assert p["min_pdf_idx"] == 16
    assert p["max_pdf_idx"] == 16

    # Test expand_to_parents cleans markers so they never reach LLM context
    expanded = expand_to_parents([{"chunk_id": "c1", "parent_id": p["parent_id"]}], {p["parent_id"]: p})
    assert len(expanded) == 1
    assert "<!--page:" not in expanded[0]["text"]
    assert expanded[0]["min_page_no"] == 17
    assert expanded[0]["min_pdf_idx"] == 16
    print("[PASS] test_6_parent_metadata_propagation")


# 7. Child metadata propagation
def test_7_child_metadata_propagation():
    parent = {
        "parent_id": "parent-001",
        "chapter_no": 4,
        "chapter_title": "Dynamic Programming",
        "section_title": "4.1 Policy Evaluation",
        "headings": ["Chapter 4", "4.1"],
        "min_page_no": 89,
        "max_page_no": 91,
        "min_pdf_idx": 102,
        "max_pdf_idx": 104,
    }
    chunk_idx = [0]
    base = make_base(parent, "text", chunk_idx, "Sample text content.", "book")

    assert base["chapter_no"] == 4
    assert base["chapter_title"] == "Dynamic Programming"
    assert base["section_title"] == "4.1 Policy Evaluation"
    assert base["min_page_no"] == 89
    assert base["max_page_no"] == 91
    assert base["min_pdf_idx"] == 102
    assert base["max_pdf_idx"] == 104
    print("[PASS] test_7_child_metadata_propagation")


# 8. Table, figure, and formula metadata
def test_8_multimodal_metadata():
    parent = {
        "parent_id": "parent-002",
        "chapter_no": 6,
        "chapter_title": "Temporal-Difference Learning",
        "section_title": "6.5 Q-Learning",
        "headings": ["Chapter 6", "6.5"],
        "min_page_no": 157,
        "max_page_no": 159,
        "min_pdf_idx": 170,
        "max_pdf_idx": 172,
    }
    config = {"TABLE_MAX_WORDS": 300, "TABLE_SUMMARY": False}

    # Table
    tbl_text = "| State | Q |\n|---|---|\n| s1 | 0.5 |"
    t_chunks, _ = build_table_chunks(tbl_text, parent, [0], "book", config)
    assert len(t_chunks) == 1
    assert t_chunks[0]["min_page_no"] == 157
    assert t_chunks[0]["min_pdf_idx"] == 170

    # Figure
    fig_text = "![Figure 6.1](images/fig6_1.png)\nFigure 6.1: Q-learning backup diagram."
    f_chunks, _ = build_figure_chunks(fig_text, parent, [0], "book", [])
    assert len(f_chunks) == 1
    assert f_chunks[0]["min_page_no"] == 157
    assert f_chunks[0]["min_pdf_idx"] == 170

    # Formula matching by PDF index
    formulas_data = [
        {
            "formula_id": "f1",
            "page_idx": 170,
            "printed_page": 157,
            "equation_number": "6.8",
            "formula_text": "Q(S, A) <- Q(S, A) + alpha * [R + gamma * max Q(S', a) - Q(S, A)]",
        }
    ]
    fo_chunks = build_formula_chunks(parent, [0], "book", formulas_data, "")
    assert len(fo_chunks) == 1
    assert fo_chunks[0]["min_page_no"] == 157
    assert fo_chunks[0]["min_pdf_idx"] == 170
    assert fo_chunks[0]["formula_info"]["equation_number"] == "6.8"
    print("[PASS] test_8_multimodal_metadata")


# 9. Missing markers without fabricated page values
def test_9_missing_markers_without_fabricated_values():
    content = "Some text with completely missing page markers."
    min_p, max_p, min_pdf, max_pdf = page_range_from_content(content)
    assert min_p is None
    assert max_p is None
    assert min_pdf is None
    assert max_pdf is None

    # Parent creation without page markers must not invent page 1 or 0
    sections = [{
        "heading": "Unknown",
        "level": 1,
        "section_title": "Unknown",
        "headings_hierarchy": ["Unknown"],
        "content": content,
        "min_page_no": None,
        "max_page_no": None,
        "min_pdf_idx": None,
        "max_pdf_idx": None,
    }]
    parents = build_parents(sections, [], "book", {"PARENT_CHUNK_WORDS": 700, "PARENT_MIN_WORDS": 5})
    assert len(parents) == 1
    p = parents[0]
    assert p["min_page_no"] is None
    assert p["max_page_no"] is None
    assert p["min_pdf_idx"] is None
    assert p["max_pdf_idx"] is None
    print("[PASS] test_9_missing_markers_without_fabricated_values")


# 10. Retrieval page filtering
def test_10_retrieval_page_filtering():
    sample_chunks = [
        {"chunk_id": "c1", "min_page_no": 10, "max_page_no": 12, "chapter_no": 1},
        {"chunk_id": "c2", "min_page_no": 15, "max_page_no": 18, "chapter_no": 1},
        {"chunk_id": "c3", "min_page_no": None, "max_page_no": None, "chapter_no": 1},
    ]

    def filter_fn(c, page_no):
        p_min = c.get("min_page_no") if c.get("min_page_no") is not None else c.get("page_start")
        p_max = c.get("max_page_no") if c.get("max_page_no") is not None else c.get("page_end")
        if p_min is None or p_max is None or p_min == -1 or p_max == -1:
            return False
        return p_min <= page_no <= p_max

    # Filter for page 11 (should match c1 only)
    matched_11 = [c["chunk_id"] for c in sample_chunks if filter_fn(c, 11)]
    assert matched_11 == ["c1"]

    # Filter for page 16 (should match c2 only)
    matched_16 = [c["chunk_id"] for c in sample_chunks if filter_fn(c, 16)]
    assert matched_16 == ["c2"]

    # Filter for page 20 (should match none)
    matched_20 = [c["chunk_id"] for c in sample_chunks if filter_fn(c, 20)]
    assert matched_20 == []
    print("[PASS] test_10_retrieval_page_filtering")


if __name__ == "__main__":
    test_1_page_marker_parsing()
    test_2_multiple_page_markers()
    test_3_printed_page_vs_pdf_index_distinction()
    test_4_chapter_assignment_using_pdf_index()
    test_5_marker_preservation_through_section_parsing()
    test_6_parent_metadata_propagation()
    test_7_child_metadata_propagation()
    test_8_multimodal_metadata()
    test_9_missing_markers_without_fabricated_values()
    test_10_retrieval_page_filtering()
