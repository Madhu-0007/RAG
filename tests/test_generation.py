"""
test_generation.py — Validate scope detection, context formatting, and citation guardrails.
"""

from unittest.mock import MagicMock, patch

from langchain_ollama import ChatOllama

from src.rag.generation.generator import (
    RAGGenerator,
    apply_citation_guardrail,
    detect_scope,
    format_context,
    format_sources,
    is_full_abstention,
)
from src.rag.generation.verifier import (
    audit_generation,
    parse_verifier_json,
    sanitize_answer,
)


def test_detect_scope():
    assert detect_scope("What happens in chapter 3?") == (3, None)
    assert detect_scope("Explain the equation on page 55") == (None, 55)
    assert detect_scope("In Chapter 4 on page 88 what is dynamic programming?") == (4, 88)
    assert detect_scope("What is reinforcement learning?") == (None, None)
    print("[PASS] test_detect_scope passed.")


def test_format_context_and_sources():
    sample_results = [
        {
            "chunk_id": "book-c0001",
            "parent_id": "book-parent-0001",
            "type": "text",
            "role": "context",
            "text": "Markov Decision Processes provide a formal mathematical framework.",
            "chunk": {
                "metadata": {
                    "chunk_id": "book-c0001",
                    "chapter_no": 3,
                    "section_title": "3.1 The Agent-Environment Interface",
                    "min_page_no": 47,
                    "max_page_no": 48,
                    "chunk_type": "text",
                }
            },
        },
        {
            "chunk_id": "book-c0002",
            "parent_id": "book-parent-0001",
            "type": "figure",
            "role": "linked",
            "text": "Figure: Agent-environment interaction loop.",
            "chunk": {
                "metadata": {
                    "chunk_id": "book-c0002",
                    "chapter_no": 3,
                    "section_title": "3.1",
                    "min_page_no": 48,
                    "max_page_no": 48,
                    "chunk_type": "figure",
                }
            },
        },
    ]

    context_str, source_records = format_context(sample_results)
    assert "[S1]" in context_str
    assert "[S2]" in context_str
    assert "Chapter 3" in context_str
    assert len(source_records) == 2

    sources_str = format_sources(source_records)
    assert "[S1]" in sources_str
    assert "(cross-ref)" in sources_str
    print("[PASS] test_format_context_and_sources passed.")


def test_citation_guardrail():
    retrieved_meta = [
        {"chapter_no": 3, "min_page_no": 47, "max_page_no": 50},
    ]

    # Valid citation within retrieved scope
    valid_text = "MDPs formalize sequential decision making [Chapter 3, p. 48]."
    guarded_valid = apply_citation_guardrail(valid_text, retrieved_meta)
    assert "[Chapter 3, p. 48]" in guarded_valid

    # Hallucinated chapter citation
    hallucinated_text = "MDPs are discussed in [Chapter 9, p. 200]."
    guarded_invalid = apply_citation_guardrail(hallucinated_text, retrieved_meta)
    assert "[Chapter 9, p. 200]" not in guarded_invalid

    # Out-of-range [S#] source citation while preserving valid [S1]
    oor_text = "Value iteration updates all states [S1] while extra [S5] and [S14] are invalid."
    guarded_oor = apply_citation_guardrail(oor_text, retrieved_meta)
    assert "[S1]" in guarded_oor
    assert "[S5]" not in guarded_oor
    assert "[S14]" not in guarded_oor
    print("[PASS] test_citation_guardrail passed.")


def _make_sample_results(n: int = 1):
    results = []
    for i in range(1, n + 1):
        results.append(
            {
                "chunk_id": f"c{i}",
                "parent_id": f"p{i}",
                "type": "parent_section",
                "role": "context",
                "text": (
                    f"Passage {i}: Policy iteration alternates policy evaluation and policy improvement "
                    "to compute optimal value functions and policies."
                ),
                "chunk": {
                    "metadata": {
                        "chunk_id": f"c{i}",
                        "parent_id": f"p{i}",
                        "chapter_no": 4,
                        "section_no": "4.3",
                        "section_title": "4.3 Policy Iteration",
                        "min_page_no": 80,
                        "max_page_no": 81,
                        "chunk_type": "parent_section",
                    }
                },
            }
        )
    return results


def _verifier_cfg():
    return {
        "LLM_MODEL": "gemma3:4b",
        "ANSWER_PROMPT": "PROMPT\n{context}\n{question}",
        "MAX_PARENTS": 5,
        "MAX_CONTEXT_WORDS": 3400,
        "NUM_CTX": 8192,
        "VERIFIER_ENABLED": True,
        "VERIFIER_MAX_REPAIRS": 1,
    }


def test_sanitize_curly_apostrophe_audit_preamble_and_footer():
    leaked = (
        "Okay, here\u2019s a revised answer based on your audit findings, strictly supported by the provided context.\n\n"
        "**Revised Answer:**\n\n"
        "Policy iteration alternates evaluation and improvement [S1].\n\n"
        "---\n\n"
        "**Notes on Changes and Justification:**\n"
        "* **Strictly Supported:** Removed speculative claims.\n\n"
        "This revised answer adheres precisely to your rules.\n\n"
        "Question: How does policy iteration work?"
    )
    cleaned, meta = sanitize_answer(leaked)
    assert cleaned == "Policy iteration alternates evaluation and improvement [S1]."
    assert meta["modified"] is True
    assert meta["used_fallback"] is False
    assert "Notes on Changes" not in cleaned
    assert "Revised Answer" not in cleaned
    assert "Question:" not in cleaned


def test_sanitize_status_only_endorsement_falls_back_to_draft():
    draft = "The eligibility trace updates as e_t = gamma * lambda * e_{t-1} + grad v(S_t, w_t) [S1]."
    leak1 = "The answer is correct and fully supported by the context. [S1]"
    out1, meta1 = sanitize_answer(leak1, draft_fallback=draft)
    assert out1 == draft
    assert meta1["status_only"] is True
    assert meta1["used_fallback"] is True

    leak2 = (
        "The answer is correct and fully supported by the provided context. "
        "It accurately describes the updates for both the eligibility trace vector (**e**) "
        "and the weight vector (**w**) as presented in Figure 9.1 and the associated text. "
        "The citations (S3, S6, S7) are also accurate."
    )
    out2, meta2 = sanitize_answer(leak2, draft_fallback=draft)
    assert out2 == draft
    assert meta2["status_only"] is True
    assert meta2["used_fallback"] is True


def test_sanitize_draft_accurate_meta_falls_back_to_draft():
    draft = "Michie\u2019s MENACE machine selected moves from matchboxes and updated beads after wins and losses [S3]."
    leak = (
        "The draft answer is accurate and directly supported by the provided context. "
        "It correctly describes how Michie\u2019s MENACE machine chose moves and learned from wins/losses, "
        "citing the relevant sections [S3]."
    )
    out, meta = sanitize_answer(leak, draft_fallback=draft)
    assert out == draft
    assert meta["status_only"] is True
    assert meta["used_fallback"] is True


def test_sanitize_inline_supported_by_quote_wrapper():
    wrapped = (
        "The answer is supported by [S2] which states: "
        "\u201cThe target for a two-step backup might be R_{t+1} + gamma R_{t+2} + gamma^2 V_t(S_{t+2}).\u201d"
    )
    out, meta = sanitize_answer(wrapped)
    assert "The answer is supported by" not in out
    assert "which states:" not in out
    assert "The target for a two-step backup might be" in out
    assert "[S2]" in out
    assert meta["used_fallback"] is False


def test_sanitize_echoed_parent_header_and_bare_citation_line():
    hdr_leak = (
        "[S1] Chapter 4, Section 4.1 (4.1 Policy Evaluation), pp. 92-93 | parent_section\n"
        "Policy evaluation iteratively applies the Bellman expectation backup [S1]."
    )
    out_hdr, _ = sanitize_answer(hdr_leak)
    assert out_hdr == "Policy evaluation iteratively applies the Bellman expectation backup [S1]."

    bare_leak = "[S1], [S2], [S3]\n\nGeneralized policy iteration alternates evaluation and improvement [S1]."
    out_bare, _ = sanitize_answer(bare_leak)
    assert out_bare == "Generalized policy iteration alternates evaluation and improvement [S1]."

    hdr_only = "[S1] Chapter 5, Section: Bibliographical and Historical Remarks, pp. 139-140 | parent_section"
    out_only, meta_only = sanitize_answer(hdr_only)
    assert out_only == ""
    assert meta_only["empty"] is True


def test_parse_verifier_json_fences_and_verdict_normalization():
    fenced = '```json\n{"verdict": "OK", "fixed_answer": ""}\n```'
    assert parse_verifier_json(fenced) == {"verdict": "keep", "fixed_answer": ""}

    assert parse_verifier_json('{"verdict": "valid", "fixed_answer": ""}') == {"verdict": "keep", "fixed_answer": ""}
    assert parse_verifier_json('{"verdict": "supported"}') == {"verdict": "keep", "fixed_answer": ""}
    assert parse_verifier_json('{"verdict": "revise", "fixed_answer": "Clean [S1]."}') == {
        "verdict": "fixed",
        "fixed_answer": "Clean [S1].",
    }
    assert parse_verifier_json('{"verdict": "not_found", "fixed_answer": ""}') == {
        "verdict": "abstain",
        "fixed_answer": "",
    }
    assert parse_verifier_json('{"verdict": "fixed", "fixed_answer": 123}') is None
    assert parse_verifier_json("not json at all") is None


def test_verifier_json_verdict_keep_preserves_draft():
    mock_llm = MagicMock()
    r1 = MagicMock()
    # Trigger novel_nums in audit_generation (99 is not in context) so verifier runs
    r1.content = "Policy iteration alternates evaluation and improvement in 99 sweeps [S1]."
    r2 = MagicMock()
    r2.content = '{"verdict": "keep", "fixed_answer": ""}'
    mock_llm.invoke.side_effect = [r1, r2]

    gen = RAGGenerator(llm=mock_llm, config=_verifier_cfg())
    res = gen.generate("How does policy iteration work?", _make_sample_results(1))

    assert res["status"] == "success"
    assert res["verification"]["triggered"] is True
    assert res["verification"]["repaired"] is False
    assert res["answer"] == "Policy iteration alternates evaluation and improvement in 99 sweeps [S1]."


def test_verifier_json_verdict_fixed_sanitizes_and_guards():
    mock_llm = MagicMock()
    r1 = MagicMock()
    r1.content = "Policy iteration uses 99 sweeps and unknown PPO clips [S1]."
    r2 = MagicMock()
    r2.content = (
        '{"verdict": "fixed", "fixed_answer": '
        '"Here\u2019s a revised answer:\\n\\nPolicy iteration alternates policy evaluation and policy improvement [S1] [S9]."}'
    )
    mock_llm.invoke.side_effect = [r1, r2]

    gen = RAGGenerator(llm=mock_llm, config=_verifier_cfg())
    res = gen.generate("How does policy iteration work?", _make_sample_results(1))

    assert res["status"] == "success"
    assert res["verification"]["triggered"] is True
    assert res["verification"]["repaired"] is True
    assert res["answer"] == "Policy iteration alternates policy evaluation and policy improvement [S1]."
    assert "[S9]" not in res["answer"]
    assert "Here" not in res["answer"]


def test_verifier_json_verdict_abstain_sets_abstained_status():
    mock_llm = MagicMock()
    r1 = MagicMock()
    r1.content = "PPO uses a clipped surrogate objective with 99 epochs [S1]."
    r2 = MagicMock()
    r2.content = '{"verdict": "abstain", "fixed_answer": "I couldn\'t find this in the textbook."}'
    mock_llm.invoke.side_effect = [r1, r2]

    gen = RAGGenerator(llm=mock_llm, config=_verifier_cfg())
    res = gen.generate("How does PPO work?", _make_sample_results(1))

    assert res["status"] == "abstained"
    assert res["verification"]["triggered"] is True
    assert res["verification"]["repaired"] is True
    assert res["answer"] == "I couldn't find this in the textbook."


def test_verifier_malformed_json_falls_back_safely():
    # 1) Non-JSON status leak -> keeps draft_answer (repaired=False)
    mock_llm = MagicMock()
    r1 = MagicMock()
    r1.content = "Policy iteration alternates evaluation and improvement in 99 sweeps [S1]."
    r2 = MagicMock()
    r2.content = "The answer is correct and fully supported by the context. [S1]"
    mock_llm.invoke.side_effect = [r1, r2]

    gen = RAGGenerator(llm=mock_llm, config=_verifier_cfg())
    res = gen.generate("How does policy iteration work?", _make_sample_results(1))
    assert res["verification"]["repaired"] is False
    assert res["answer"] == "Policy iteration alternates evaluation and improvement in 99 sweeps [S1]."

    # 2) Broken JSON -> keeps draft_answer (repaired=False)
    mock_llm_broken = MagicMock()
    r2_broken = MagicMock()
    r2_broken.content = '{"verdict": "fixed", "fixed_answer": "Truncated output...'
    mock_llm_broken.invoke.side_effect = [r1, r2_broken]
    gen_broken = RAGGenerator(llm=mock_llm_broken, config=_verifier_cfg())
    res_broken = gen_broken.generate("How does policy iteration work?", _make_sample_results(1))
    assert res_broken["verification"]["repaired"] is False
    assert res_broken["answer"] == "Policy iteration alternates evaluation and improvement in 99 sweeps [S1]."

    # 3) Non-JSON clean revision with preamble -> strips preamble & uses revision (repaired=True)
    mock_llm_clean = MagicMock()
    r2_clean = MagicMock()
    r2_clean.content = "Okay, here\u2019s a revised answer:\n\nPolicy iteration alternates policy evaluation and policy improvement [S1]."
    mock_llm_clean.invoke.side_effect = [r1, r2_clean]
    gen_clean = RAGGenerator(llm=mock_llm_clean, config=_verifier_cfg())
    res_clean = gen_clean.generate("How does policy iteration work?", _make_sample_results(1))
    assert res_clean["verification"]["repaired"] is True
    assert res_clean["answer"] == "Policy iteration alternates policy evaluation and policy improvement [S1]."


def test_citation_guardrail_compound_paren_and_decimal_tags():
    sources = [{"chapter_no": 4, "min_page_no": 80, "max_page_no": 85} for _ in range(5)]
    text = "Updates use [S1, S9], (S1, S7), and (S1, S3), but not [S7.2] or [S1, S7.2]."
    guarded = apply_citation_guardrail(text, sources)
    assert "[S1]," in guarded
    assert "[S1, S3]" in guarded
    assert "[S9]" not in guarded
    assert "(S1, S7)" not in guarded
    assert "(S1, S3)" not in guarded
    assert "[S7.2]" not in guarded
    assert "or [S1]." in guarded


def test_starred_section_heading_no_false_audit_trigger():
    sources = [
        {
            "label": "[S1]",
            "header": "Chapter 5, Section: _\u2217_ **5.8 Importance Sampling on Truncated Returns**, p. 136 | parent_section",
            "section_no": "",
            "section_title": "_\u2217_ **5.8 Importance Sampling on Truncated Returns**",
            "text": (
                "## _\u2217_ **5.8 Importance Sampling on Truncated Returns**\n"
                "Ordinary and weighted importance sampling estimators can be modified to weight truncated returns "
                "according to the termination-aware importance sampling ratio over partial trajectories."
            ),
        }
    ]
    audit = audit_generation(
        "How does Section 5.8 handle importance sampling on truncated returns?",
        "Importance sampling weights truncated returns using partial trajectory ratios [S1].",
        sources,
    )
    assert audit["triggered"] is False
    assert audit["missing_from_context"] == []

    # Concise single-target table/equation answer should not false-trigger omitted_supported
    table_sources = [
        {
            "label": "[S1]",
            "header": "Chapter 3, p. 50 | table",
            "table_info": {"caption": "Table 3.1 Transition probabilities"},
            "text": "Table 3.1 lists transition probability 1 - alpha from high to low when searching.",
        }
    ]
    table_audit = audit_generation(
        "In Table 3.1, what is the probability of moving from high to low?",
        "1 - alpha [S1]",
        table_sources,
    )
    assert table_audit["omitted_supported"] == []


def test_partial_abstention_keeps_success_status():
    mock_llm = MagicMock()
    r1 = MagicMock()
    r1.content = "Policy iteration alternates evaluation and improvement [S1]. The context does not describe Part B."
    mock_llm.invoke.return_value = r1

    gen = RAGGenerator(llm=mock_llm, config=_verifier_cfg())
    res = gen.generate("Explain policy iteration and Part B.", _make_sample_results(1))
    assert res["status"] == "success"

    # Long essay ending with a stray refusal line is not misclassified by is_full_abstention
    long_essay = " ".join(["Policy iteration alternates evaluation and improvement [S1]."] * 60) + "\n\nI couldn't find this in the textbook."
    assert is_full_abstention(long_essay) is False

    # Full abstention starting with "The context does not provide..." and no cited claims IS abstained
    full_refusal = (
        "The context does not provide information about Dabney et al. (2018) or Implicit Quantile Networks (IQN). "
        "It describes Sarsa(lambda) and eligibility traces in reinforcement learning."
    )
    assert is_full_abstention(full_refusal) is True


def test_chat_ollama_uses_bind_json_on_repair_only():
    real_llm = ChatOllama(model="gemma3:4b", temperature=0.0)
    draft_resp = MagicMock()
    draft_resp.content = "Policy iteration runs 99 full sweeps across every state and action [S1]."
    repair_resp = MagicMock()
    repair_resp.content = '{"verdict": "fixed", "fixed_answer": "Policy iteration alternates evaluation and improvement [S1]."}'

    bound_mock = MagicMock()
    bound_mock.invoke.return_value = repair_resp

    with patch.object(ChatOllama, "invoke", return_value=draft_resp) as mock_invoke, patch.object(
        ChatOllama, "bind", return_value=bound_mock
    ) as mock_bind:
        gen = RAGGenerator(llm=real_llm, config=_verifier_cfg())
        res = gen.generate("How does policy iteration work?", _make_sample_results(1))

    assert mock_invoke.call_count == 1
    mock_bind.assert_called_once_with(format="json")
    assert bound_mock.invoke.call_count == 1
    assert res["verification"]["repaired"] is True
    assert res["answer"] == "Policy iteration alternates evaluation and improvement [S1]."


def test_post_repair_persistent_ungrounded_acronym_abstains():
    mock_llm = MagicMock()
    r1 = MagicMock()
    r1.content = "PPO clips the policy ratio during updates."
    r2 = MagicMock()
    r2.content = '{"verdict": "fixed", "fixed_answer": "PPO uses a clipped surrogate objective to update neural policy weights [S1]."}'
    mock_llm.invoke.side_effect = [r1, r2]

    gen = RAGGenerator(llm=mock_llm, config=_verifier_cfg())
    res = gen.generate("How does PPO work?", _make_sample_results(1))

    assert res["status"] == "abstained"
    assert res["answer"] == "I couldn't find this in the textbook."


def test_review_regressions_preamble_math_parens_fenced_json_and_refusals():
    # 1. Greedy preamble must not swallow substantive prose across commas or paragraphs
    prose_comma = "Based on the provided context, policy iteration evaluates a policy, and then improves it [S1]."
    out_comma, _ = sanitize_answer(prose_comma)
    assert out_comma == "Policy iteration evaluates a policy, and then improves it [S1]."

    prose_para = (
        "According to the provided textbook context, Sutton defines returns as G_t = R_{t+1} + gamma G_{t+1}.\n\n"
        "This holds for episodic tasks [S1]."
    )
    out_para, _ = sanitize_answer(prose_para)
    assert out_para.startswith("Sutton defines returns")
    assert "This holds for episodic tasks [S1]." in out_para

    # 2. Math notation V(S1) / P(S0) must not be corrupted by parenthetical citation conversion
    sources = [{"chapter_no": 4, "min_page_no": 80, "max_page_no": 85} for _ in range(3)]
    math_text = "Value V(S1) and P(S0) equals 0 [S1], while (S2) is a citation."
    guarded_math = apply_citation_guardrail(math_text, sources)
    assert "V(S1)" in guarded_math
    assert "P(S0)" in guarded_math
    assert "[S1]" in guarded_math
    assert "[S2]" in guarded_math

    # 3. Truncated markdown-fenced JSON must fall back to draft without leaking raw fences
    mock_llm = MagicMock()
    r1 = MagicMock()
    r1.content = "Policy iteration alternates evaluation and improvement in 99 sweeps [S1]."
    r2 = MagicMock()
    r2.content = '```json\n{"verdict": "fixed", "fixed_answer": "Truncated output...'
    mock_llm.invoke.side_effect = [r1, r2]
    gen = RAGGenerator(llm=mock_llm, config=_verifier_cfg())
    res = gen.generate("How does policy iteration work?", _make_sample_results(1))
    assert res["verification"]["repaired"] is False
    assert res["answer"] == "Policy iteration alternates evaluation and improvement in 99 sweeps [S1]."
    assert "```" not in res["answer"]

    # 4. "There is no mention..." and plural "passages do not..." trigger full abstention
    assert is_full_abstention("There is no mention of PPO in the provided context.") is True
    assert is_full_abstention("The retrieved passages do not contain information about MuZero.") is True


def test_colocated_locator_no_false_trigger_and_citation_preserve():
    sources = [
        {
            "label": "[S1]",
            "header": "Chapter 5, Section 5.3, p. 99 | text",
            "chapter_no": 5,
            "section_no": "5.3",
            "section_title": "5.3 Monte Carlo Control without Exploring Starts",
            "min_page_no": 99,
            "max_page_no": 100,
            "text": (
                "Figure 5.4 shows an algorithm that picks S_0 in S and A_0 in A(S_0) "
                "with probability > 0, averages returns G, and updates pi(s) greedily. "
            )
            + " ".join(["detail"] * 30),
        },
        {
            "label": "[S2]",
            "header": "Chapter 14, Section 14.3, p. 340 | text",
            "chapter_no": 14,
            "section_no": "14.3",
            "section_title": "14.3 Temporal-Difference Models",
            "min_page_no": 340,
            "max_page_no": 341,
            "text": "Section 14.3 discusses reinforcement learning temporal difference models. " + " ".join(["x"] * 25),
        },
        {
            "label": "[S3]",
            "header": "Chapter 14, Section 14.4, p. 343 | text",
            "chapter_no": 14,
            "section_no": "14.4",
            "section_title": "14.4 Option-Critic",
            "min_page_no": 343,
            "max_page_no": 344,
            "text": "Section 14.4 covers actor-critic neural architectures in detail. " + " ".join(["y"] * 25),
        },
    ]
    # Co-located Figure 5.4 + Section 5.3 with valid cited answer must NOT falsely trigger repair
    audit_coloc = audit_generation(
        "In Monte Carlo ES (Figure 5.4, Section 5.3), how does the algorithm choose the starting pair and update pi(s)?",
        "It chooses S_0 and A_0 with probability > 0 and averages returns G before updating pi(s) [S1].",
        sources,
    )
    assert "omitted_supported" not in "|".join(audit_coloc["reasons"])

    # Truly distinct multi-part targets must STILL trigger omitted_supported
    audit_multi = audit_generation(
        "Compare Section 14.3 temporal models and Section 14.4 option-critic architectures.",
        "Section 14.3 discusses temporal-difference reinforcement learning models [S2].",
        sources,
    )
    assert "section 14.4" in audit_multi["omitted_supported"]

    # Omission-only repair that strips all [S#] citations must keep cited draft
    mock_llm = MagicMock()
    r1 = MagicMock()
    r1.content = "Section 4.3 covers policy iteration effectively [S1]."
    r2 = MagicMock()
    r2.content = '{"verdict": "fixed", "fixed_answer": "Policy iteration and actor-critic architectures both improve policies."}'
    mock_llm.invoke.side_effect = [r1, r2]
    gen = RAGGenerator(llm=mock_llm, config=_verifier_cfg())
    res = gen.generate(
        "Compare Section 4.3 policy iteration and Section 14.4 actor-critic architectures.",
        [
            {
                "chunk_id": "c1",
                "parent_id": "p1",
                "type": "parent_section",
                "role": "context",
                "text": "Section 4.3 covers Policy Iteration in detail. " + " ".join(["detail"] * 30),
                "chunk": {"metadata": {"chunk_id": "c1", "parent_id": "p1", "chapter_no": 4, "section_no": "4.3", "section_title": "4.3 Policy Iteration", "min_page_no": 80, "max_page_no": 81, "chunk_type": "parent_section"}},
            },
            {
                "chunk_id": "c2",
                "parent_id": "p2",
                "type": "parent_section",
                "role": "context",
                "text": "Section 14.4 discusses actor-critic architectures in detail. " + " ".join(["detail"] * 30),
                "chunk": {"metadata": {"chunk_id": "c2", "parent_id": "p2", "chapter_no": 14, "section_no": "14.4", "section_title": "14.4 Actor", "min_page_no": 343, "max_page_no": 344, "chunk_type": "parent_section"}},
            },
        ],
    )
    assert res["verification"]["repaired"] is False
    assert "[S1]" in res["answer"]


if __name__ == "__main__":
    test_detect_scope()
    test_format_context_and_sources()
    test_citation_guardrail()
