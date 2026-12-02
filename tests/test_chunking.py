"""
test_chunking.py — Validate text chunking, table parsing, section hierarchy, and parent-child expansion.
"""

from src.rag.chunking.parent_child import (
    build_parents,
    expand_to_parents,
    parse_sections,
)
from src.rag.chunking.strategies import (
    assign_formula_chunks,
    build_formula_chunks,
    find_tables,
    normalize_label,
    sentence_split,
    split_table_rows,
    text_chunks,
    word_count,
)


def test_word_count_and_normalize():
    assert word_count("Hello world from RAG!") == 4
    assert normalize_label("Fig. 2.1") == "figure 2.1"
    assert normalize_label("TABLE   3") == "table 3"
    print("[PASS] test_word_count_and_normalize passed.")


def test_sentence_split_and_text_chunks():
    text = (
        "This is sentence one. This is sentence two! And here is sentence three? "
        "Finally sentence four."
    )
    sentences = sentence_split(text)
    assert len(sentences) == 4
    assert sentences[0] == "This is sentence one."

    # Test chunking with small word budget
    chunks = text_chunks(text, chunk_words=10, overlap_pct=0.2)
    assert len(chunks) >= 2
    # Ensure no empty chunks
    assert all(len(c.strip()) > 0 for c in chunks)
    print("[PASS] test_sentence_split_and_text_chunks passed.")


def test_table_parsing_and_splitting():
    md_table = """
| State | Value | Action |
| --- | --- | --- |
| S0 | 0.5 | A1 |
| S1 | 1.2 | A2 |
| S2 | -0.1 | A1 |
"""
    valid, malformed = find_tables(md_table)
    assert len(valid) == 1
    assert len(malformed) == 0
    t = valid[0]
    assert t["n_rows"] == 3
    assert t["n_cols"] == 3
    assert t["header_row"] == ["State", "Value", "Action"]

    # Test splitting with low max_words to force split
    slices = split_table_rows(t, max_words=5)
    assert len(slices) >= 2
    print("[PASS] test_table_parsing_and_splitting passed.")


def test_section_parsing_and_parents():
    content = """# Reinforcement Learning
Introduction paragraph. <!--page:1:pdf14-->

## Chapter 1: The Reinforcement Learning Problem
Section overview. <!--page:1:pdf14-->

### 1.1 Reinforcement Learning
Detailed description of reinforcement learning concepts.
Agents learn by interacting with environments. <!--page:2:pdf15-->
"""
    sections = parse_sections(content)
    assert len(sections) == 3
    assert sections[0]["heading"] == "Reinforcement Learning"
    assert sections[1]["heading"] == "Chapter 1: The Reinforcement Learning Problem"
    assert sections[2]["heading"] == "1.1 Reinforcement Learning"

    chapters = [{"no": 1, "chapter_title": "The Reinforcement Learning Problem", "start_page": 1, "end_page": 20}]
    config = {"PARENT_CHUNK_WORDS": 700, "PARENT_MIN_WORDS": 10}
    parents = build_parents(sections, chapters, "test_book", config)
    assert len(parents) >= 1
    assert parents[0]["parent_id"].startswith("test_book-parent-")
    print("[PASS] test_section_parsing_and_parents passed.")


def test_expand_to_parents():
    parents_map = {
        "p1": {"parent_id": "p1", "text": "Parent section 1 content text.", "word_count": 5},
        "p2": {"parent_id": "p2", "text": "Parent section 2 content text.", "word_count": 5},
    }
    top_children = [
        {"chunk_id": "c1", "metadata": {"parent_id": "p1"}, "score": 0.9, "rank": 1},
        {"chunk_id": "c2", "metadata": {"parent_id": "p1"}, "score": 0.8, "rank": 2},  # duplicate parent
        {"chunk_id": "c3", "metadata": {"parent_id": "p2"}, "score": 0.7, "rank": 3},
    ]

    expanded = expand_to_parents(top_children, parents_map, max_parents=3, max_words=100)
    assert len(expanded) == 2
    assert expanded[0]["parent_id"] == "p1"
    assert expanded[1]["parent_id"] == "p2"
    assert expanded[0]["source_child_id"] == "c1"
    print("[PASS] test_expand_to_parents passed.")


def test_formula_boundary_ownership_and_no_duplicates():
    """Verify boundary-page and markerless continuation formulas attach once to owning parent without loss."""
    parents = [
        {
            "parent_id": "book-parent-001",
            "chapter_no": 2,
            "section_title": "2.4 Tracking a Nonstationary Problem",
            "headings": ["2.4 Tracking a Nonstationary Problem"],
            "min_page_no": 38,
            "max_page_no": 39,
            "min_pdf_idx": 51,
            "max_pdf_idx": 52,
            "text": "<!--page:38:pdf51-->\nTop text.\n<!--page:39:pdf52-->\nConvergence Q_k+1 = Q_k + alpha * (R_k - Q_k) (2.5) holds.",
        },
        {
            "parent_id": "book-parent-002",
            "chapter_no": 2,
            "section_title": "2.4 Tracking a Nonstationary Problem",
            "headings": ["2.4 Tracking a Nonstationary Problem"],
            "min_page_no": 38,
            "max_page_no": 39,
            "min_pdf_idx": 51,
            "max_pdf_idx": 52,
            "text": "Trailing continuation paragraph without explicit page marker.",
        },
        {
            "parent_id": "book-parent-003",
            "chapter_no": 2,
            "section_title": "2.5 Optimistic Initial Values",
            "headings": ["2.5 Optimistic Initial Values"],
            "min_page_no": 39,
            "max_page_no": 41,
            "min_pdf_idx": 52,
            "max_pdf_idx": 54,
            "text": "<!--page:39:pdf52-->\n## 2.5 Optimistic Initial Values\nInitial values encourage exploration.",
        },
    ]
    formulas = [
        {
            "formula_id": "book-p39-f0001",
            "printed_page": 39,
            "page_idx": 52,
            "equation_number": "2.5",
            "formula_text": "Q_k+1 = Q_k + alpha * (R_k - Q_k) (2.5)",
            "formula_lines": ["Q_k+1 = Q_k + alpha * (R_k - Q_k)"],
            "image_path": "data/formulas/f0001.png",
        }
    ]

    assigned = assign_formula_chunks(parents, formulas, slug="book")
    all_chunks = []
    idx = [0]
    for p in parents:
        all_chunks.extend(
            build_formula_chunks(
                p, idx, "book", formulas, p["text"], assigned_formulas=assigned[p["parent_id"]]
            )
        )

    assert len(all_chunks) == 1
    assert all_chunks[0]["parent_id"] == "book-parent-001"
    assert all_chunks[0]["formula_info"]["formula_id"] == "book-p39-f0001"
    assert all_chunks[0]["formula_info"]["formula_page"] == 39


def test_formula_legitimate_repeats_preserved_by_location():
    """Identical formula text appearing at distinct pages/locations must both remain indexed with distinct IDs."""
    parents = [
        {
            "parent_id": "book-parent-010",
            "chapter_no": 2,
            "section_title": "2.2 Action-Value Methods",
            "headings": ["2.2 Action-Value Methods"],
            "min_page_no": 33,
            "max_page_no": 33,
            "min_pdf_idx": 46,
            "max_pdf_idx": 46,
            "text": "<!--page:33:pdf46-->\nSample average Q_t(a).",
        },
        {
            "parent_id": "book-parent-015",
            "chapter_no": 2,
            "section_title": "2.4 Incremental Implementation",
            "headings": ["2.4 Incremental Implementation"],
            "min_page_no": 37,
            "max_page_no": 37,
            "min_pdf_idx": 50,
            "max_pdf_idx": 50,
            "text": "<!--page:37:pdf50-->\nRecall sample average Q_t(a).",
        },
    ]
    formulas = [
        {
            "printed_page": 33,
            "page_idx": 46,
            "formula_text": "Q_t(a) = (R_1 + ... + R_n) / n",
            "image_path": "data/formulas/fA.png",
        },
        {
            "printed_page": 37,
            "page_idx": 50,
            "formula_text": "Q_t(a) = (R_1 + ... + R_n) / n",
            "image_path": "data/formulas/fB.png",
        },
    ]

    assigned = assign_formula_chunks(parents, formulas, slug="book")
    chunks = []
    idx = [0]
    for p in parents:
        chunks.extend(build_formula_chunks(p, idx, "book", formulas, p["text"], assigned_formulas=assigned[p["parent_id"]]))

    assert len(chunks) == 2
    assert {c["parent_id"] for c in chunks} == {"book-parent-010", "book-parent-015"}
    src_ids = [c["formula_source_id"] for c in chunks]
    assert len(set(src_ids)) == 2


def test_build_formula_chunks_seen_ids_blocks_duplicates():
    """Verify legacy per-parent caller with shared seen_formula_ids prevents cross-parent clones."""
    p1 = {"parent_id": "p1", "chapter_no": 1, "min_page_no": 10, "max_page_no": 11, "min_pdf_idx": 23, "max_pdf_idx": 24, "text": "p1"}
    p2 = {"parent_id": "p2", "chapter_no": 1, "min_page_no": 11, "max_page_no": 12, "min_pdf_idx": 24, "max_pdf_idx": 25, "text": "p2"}
    formulas = [{"formula_id": "f-shared-1", "printed_page": 11, "page_idx": 24, "formula_text": "V(s) <- V(s)"}]
    seen = set()
    idx = [0]
    c1 = build_formula_chunks(p1, idx, "book", formulas, p1["text"], seen_formula_ids=seen)
    c2 = build_formula_chunks(p2, idx, "book", formulas, p2["text"], seen_formula_ids=seen)
    assert len(c1) == 1 and len(c2) == 0


def test_expand_to_parents_unicode_starred_sections():
    """Unicode ∗ (U+2217) starred sections (3.5, 5.8, 7.9) extract section_no cleanly."""
    parents_map = {
        "p35": {"parent_id": "p35", "section_title": "_∗_ **3.5 Optimality and Approximation**", "text": "Content 3.5"},
        "p58": {"parent_id": "p58", "section_title": "_∗_ **5.8 Importance Sampling on Truncated Returns**", "text": "Content 5.8"},
        "p79": {"parent_id": "p79", "section_title": "∗ 7.9 Summary", "text": "Content 7.9"},
    }
    children = [
        {"chunk_id": "c1", "parent_id": "p35", "rank": 1},
        {"chunk_id": "c2", "parent_id": "p58", "rank": 2},
        {"chunk_id": "c3", "parent_id": "p79", "rank": 3},
    ]
    expanded = expand_to_parents(children, parents_map, max_parents=3, max_words=500)
    assert [p["section_no"] for p in expanded] == ["3.5", "5.8", "7.9"]


def test_expand_to_parents_post_strip_word_count_alignment():
    """Word count budget and metadata align with post-strip text rather than inflated pre-strip markup."""
    # Pre-strip text has page markers, image link, picture markers, and <br/> tags inflating word_count=16,
    # while clean post-strip text has only 6 words each.
    raw_a = "<!--page:38:pdf51-->\n![fig](data/images/a.png)\n<!-- Start of picture text -->\nSix clean words in parent alpha.<br/>"
    raw_b = "<!--page:39:pdf52-->\n![fig](data/images/b.png)\n<!-- End of picture text -->\nSix clean words in parent beta.<br/>"
    parents_map = {
        "pa": {"parent_id": "pa", "text": raw_a, "word_count": 20},
        "pb": {"parent_id": "pb", "text": raw_b, "word_count": 20},
    }
    children = [
        {"chunk_id": "c1", "parent_id": "pa", "rank": 1},
        {"chunk_id": "c2", "parent_id": "pb", "rank": 2},
    ]
    expanded = expand_to_parents(children, parents_map, max_parents=2, max_words=15)
    assert len(expanded) == 2
    assert expanded[0]["word_count"] == len(expanded[0]["text"].split()) == 6
    assert expanded[1]["word_count"] == len(expanded[1]["text"].split()) == 6
    assert "<!--" not in expanded[0]["text"]
    assert "![" not in expanded[0]["text"]


if __name__ == "__main__":
    test_word_count_and_normalize()
    test_sentence_split_and_text_chunks()
    test_table_parsing_and_splitting()
    test_section_parsing_and_parents()
    test_expand_to_parents()
