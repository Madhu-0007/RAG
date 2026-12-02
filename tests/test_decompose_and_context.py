"""
test_decompose_and_context.py — Unit tests for deterministic query decomposition,
ContextAssembler deduplication/budgeting/parent tracking, and Step 6 prompt templates.
"""

from __future__ import annotations

from src.rag.chunking.parent_child import expand_to_parents
from src.rag.generation.context_assembler import ContextAssembler, estimate_tokens
from src.rag.generation.prompts import ANSWER_PROMPT, FORMULA_PROMPT
from src.rag.retrieval.decompose import decompose_query, should_decompose


# ---------------------------------------------------------------------------
# Query Decomposition Tests (Step 6)
# ---------------------------------------------------------------------------


def test_decompose_multiple_numbered_refs():
    q1 = "Explain Section 14.3, 14.4, and 14.6."
    assert should_decompose(q1) is True
    subs1 = decompose_query(q1)
    assert len(subs1) == 3
    assert any("Section 14.3" in s for s in subs1)
    assert any("Section 14.4" in s for s in subs1)
    assert any("Section 14.6" in s for s in subs1)

    q2 = "What is the relationship between Equation (5.8) and Equation (5.9)?"
    assert should_decompose(q2) is True
    subs2 = decompose_query(q2)
    assert len(subs2) == 2
    assert any("Equation (5.8)" in s for s in subs2)
    assert any("Equation (5.9)" in s for s in subs2)

    q3 = "Compare Figure 3.1 and Figure 3.2."
    assert should_decompose(q3) is True
    assert decompose_query(q3) == ["Figure 3.1", "Figure 3.2"]


def test_decompose_explicit_comparison_clauses():
    assert should_decompose("Compare SARSA and Q-learning.") is True
    assert decompose_query("Compare SARSA and Q-learning.") == ["SARSA", "Q-learning"]

    q_with = "Compare Monte Carlo methods with temporal-difference learning."
    assert should_decompose(q_with) is True
    assert decompose_query(q_with) == ["Monte Carlo methods", "temporal-difference learning"]

    q_diff = "What is the difference between first-visit MC and every-visit MC?"
    assert should_decompose(q_diff) is True
    assert decompose_query(q_diff) == ["first-visit MC", "every-visit MC"]

    q_adv = "What are the advantages of TD prediction over Monte Carlo methods?"
    assert should_decompose(q_adv) is True
    assert decompose_query(q_adv) == ["TD prediction", "Monte Carlo methods"]

    q_adv_pair = "What are the advantages over dynamic programming and Monte Carlo?"
    assert should_decompose(q_adv_pair) is True
    assert decompose_query(q_adv_pair) == ["dynamic programming", "Monte Carlo"]


def test_decompose_multi_question_marks_and_coordinated_subquestions():
    q_multi_q = "What is policy evaluation? How does it differ from value iteration?"
    assert should_decompose(q_multi_q) is True
    subs_q = decompose_query(q_multi_q)
    assert subs_q == [
        "What is policy evaluation?",
        "How does it differ from value iteration?",
    ]

    q_coord = (
        "How does value iteration simplify policy iteration, "
        "and what are the states in Gambler's Problem (Example 4.3)?"
    )
    assert should_decompose(q_coord) is True
    subs_c = decompose_query(q_coord)
    assert len(subs_c) == 2
    assert "value iteration" in subs_c[0].lower()
    assert "gambler's problem" in subs_c[1].lower()

    q_three = (
        "What is eligibility trace e_t, how is it updated, "
        "and why does it decay by gamma lambda?"
    )
    assert should_decompose(q_three) is True
    assert len(decompose_query(q_three, max_subqueries=3)) == 3
    assert len(decompose_query(q_three, max_subqueries=2)) == 2


def test_decompose_never_mutates_single_topic_or_infinitive_queries():
    single_queries = [
        "What is the Bellman optimality equation?",
        "Explain Equation (4.7) in Section 4.3.",
        "How does an agent learn what to do and how to map situations to actions?",
        "How does an agent learn what actions to take and when to explore?",
        "What are the advantages of reinforcement learning?",
        "What happens in temporal-difference learning and bootstrapping?",
        "What is the figure on page 84 of the PDF?",
    ]
    for q in single_queries:
        assert should_decompose(q) is False, f"Unexpected decomposition for: {q}"
        assert decompose_query(q) == [q]

    assert should_decompose("") is False
    assert decompose_query("   ") == []


# ---------------------------------------------------------------------------
# ContextAssembler Tests (Step 3)
# ---------------------------------------------------------------------------


def test_context_assembler_dense_math_token_estimator_includes_headers():
    # Dense math characters where len(text)//3 exceeds int(words * 1.35)
    dense_math = "w_{t+1}=w_t+\\alpha\\delta_t e_t;" * 30  # ~900 chars, 30 words
    item = {
        "chunk_id": "f1",
        "parent_id": "p1",
        "type": "formula",
        "text": dense_math,
        "chunk": {
            "metadata": {
                "chunk_id": "f1",
                "parent_id": "p1",
                "chapter_no": 12,
                "section_no": "12.7",
                "section_title": "Sarsa(lambda)",
                "min_page_no": 303,
                "max_page_no": 303,
                "chunk_type": "formula",
                "formula_info": {"equation_number": "12.9"},
            }
        },
    }
    assembler = ContextAssembler(max_words=3600, max_tokens=5324, max_parents=5)
    assembled = assembler.assemble([item])
    passage = assembled.context_text
    assert "Equation Number: (12.9)" in passage
    expected_tokens = max(int(len(passage.split()) * 1.35), len(passage) // 5)
    assert assembled.estimated_tokens == expected_tokens
    assert assembled.estimated_tokens > int(assembled.total_words * 1.35)


def test_context_assembler_full_hash_avoids_200_char_prefix_collision():
    shared_prefix = "In Markov decision processes, the agent and environment interact sequentially at discrete time steps. " * 3
    assert len(shared_prefix) > 200

    items = [
        {
            "chunk_id": "c1",
            "parent_id": "p1",
            "type": "parent_section",
            "text": shared_prefix + "First section discusses state-value functions v_pi.",
            "chunk": {"metadata": {"chunk_id": "c1", "parent_id": "p1", "chunk_type": "parent_section"}},
        },
        {
            "chunk_id": "c2",
            "parent_id": "p2",
            "type": "parent_section",
            "text": shared_prefix + "Second section discusses action-value functions q_pi.",
            "chunk": {"metadata": {"chunk_id": "c2", "parent_id": "p2", "chunk_type": "parent_section"}},
        },
        {
            "chunk_id": "c2_dup",
            "parent_id": "p3",
            "type": "parent_section",
            "text": shared_prefix + "Second   section   discusses   action-value functions q_pi.",
            "chunk": {"metadata": {"chunk_id": "c2_dup", "parent_id": "p3", "chunk_type": "parent_section"}},
        },
    ]
    assembler = ContextAssembler(max_words=3600, max_tokens=5324, max_parents=5)
    assembled = assembler.assemble(items)
    assert len(assembled.sources) == 2
    assert [s.parent_id for s in assembled.sources] == ["p1", "p2"]


def test_context_assembler_child_before_parent_and_max_parents_unique():
    items = [
        # Child figure from p1 arrives BEFORE parent_section p1
        {
            "chunk_id": "fig1",
            "parent_id": "p1",
            "type": "figure",
            "text": "Figure 3.1 diagram of agent-environment loop.",
            "chunk": {
                "metadata": {
                    "chunk_id": "fig1",
                    "parent_id": "p1",
                    "chunk_type": "figure",
                    "figure_info": {"label": "Figure 3.1", "caption": "Loop"},
                }
            },
        },
        {
            "chunk_id": "p1",
            "parent_id": "p1",
            "type": "parent_section",
            "text": "Full parent section 3.1 text explaining rewards and states.",
            "chunk": {"metadata": {"chunk_id": "p1", "parent_id": "p1", "chunk_type": "parent_section"}},
        },
        {
            "chunk_id": "p2",
            "parent_id": "p2",
            "type": "parent_section",
            "text": "Full parent section 3.2 text explaining goals and returns.",
            "chunk": {"metadata": {"chunk_id": "p2", "parent_id": "p2", "chunk_type": "parent_section"}},
        },
        {
            "chunk_id": "p3",
            "parent_id": "p3",
            "type": "parent_section",
            "text": "Full parent section 3.3 text explaining episodic tasks.",
            "chunk": {"metadata": {"chunk_id": "p3", "parent_id": "p3", "chunk_type": "parent_section"}},
        },
    ]
    # max_parents=2 allows both fig1 and p1 (1 unique parent) plus p2 (2nd unique parent), truncating p3
    assembler = ContextAssembler(max_words=3600, max_tokens=5324, max_parents=2)
    assembled = assembler.assemble(items)
    assert assembled.is_truncated is True
    assert assembled.unique_parents_count == 2
    assert len(assembled.sources) == 3
    assert [s.label for s in assembled.sources] == ["[S1]", "[S2]", "[S3]"]
    assert [s.chunk_id for s in assembled.sources] == ["fig1", "p1", "p2"]


def test_context_assembler_aligns_with_expand_to_parents_word_count():
    raw_text = "<!--page:47:pdf60-->\n![fig](data/images/loop.png)\n<!-- Start of picture text -->\nAgent interacts with environment.<br/>"
    parents_map = {
        "p1": {"parent_id": "p1", "section_title": "_∗_ **3.5 Optimality**", "text": raw_text, "word_count": 20},
    }
    expanded = expand_to_parents([{"chunk_id": "c1", "parent_id": "p1", "rank": 1}], parents_map, max_parents=5, max_words=3400)
    assert expanded[0]["section_no"] == "3.5"
    assembled = ContextAssembler(max_words=3400, max_tokens=5324, max_parents=5).assemble(expanded)
    assert assembled.total_words == expanded[0]["word_count"]
    assert estimate_tokens("a b c") == max(int(3 * 1.35), 5 // 3)


# ---------------------------------------------------------------------------
# Prompts Verification (Step 6)
# ---------------------------------------------------------------------------


def test_prompts_contain_step6_rules_and_placeholders():
    formatted = ANSWER_PROMPT.format(context="[S1] ctx", question="What is Sarsa?")
    assert "[S1] ctx" in formatted
    assert "What is Sarsa?" in formatted
    lower = ANSWER_PROMPT.lower()
    assert "helper variable" in lower
    assert "subscripts" in lower
    assert "do not stop after the first part" in lower
    assert "never echo source headers" in lower
    assert "exact equation" in FORMULA_PROMPT.lower()
