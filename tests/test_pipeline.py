"""
tests/test_pipeline.py — Unit and integration tests for the End-to-End RAG Pipeline.

Covers the 9 required test scenarios:
  1. Normal factual question.
  2. Question requiring multiple passages.
  3. Mathematical/equation question.
  4. Question about a figure.
  5. Insufficient-evidence question (abstention).
  6. Empty retrieval (graceful fallback).
  7. Citation correctness (guardrail validation).
  8. Context token-budget enforcement.
  9. Ollama unavailable/model unavailable (graceful error handling).
"""

import json
from typing import Any, Dict, List
from unittest.mock import MagicMock, patch

import pytest

from src.rag.generation.context_assembler import ContextAssembler
from src.rag.generation.generator import RAGGenerator, apply_citation_guardrail
from src.rag.generation.verifier import audit_generation, strip_robotic_preambles
from src.rag.pipeline import RAGPipeline


# ---------------------------------------------------------------------------
# Fixtures and Helpers
# ---------------------------------------------------------------------------

@pytest.fixture
def mock_retrieved_results() -> List[Dict[str, Any]]:
    return [
        {
            "chunk_id": "c1",
            "parent_id": "p1",
            "type": "parent_section",
            "role": "context",
            "text": "Reinforcement learning is learning what to do—how to map situations to actions—so as to maximize a numerical reward signal.",
            "chunk": {
                "metadata": {
                    "chunk_id": "c1",
                    "parent_id": "p1",
                    "chapter_no": 1,
                    "section_no": "1.1",
                    "section_title": "Reinforcement Learning",
                    "min_page_no": 1,
                    "max_page_no": 2,
                    "chunk_type": "parent_section",
                }
            },
        },
        {
            "chunk_id": "c2",
            "parent_id": "p2",
            "type": "parent_section",
            "role": "context",
            "text": "The agent and environment interact at each of a sequence of discrete time steps, t = 0, 1, 2, 3...",
            "chunk": {
                "metadata": {
                    "chunk_id": "c2",
                    "parent_id": "p2",
                    "chapter_no": 3,
                    "section_no": "3.1",
                    "section_title": "The Agent-Environment Interface",
                    "min_page_no": 47,
                    "max_page_no": 48,
                    "chunk_type": "parent_section",
                }
            },
        },
    ]


@pytest.fixture
def mock_figure_result() -> List[Dict[str, Any]]:
    return [
        {
            "chunk_id": "fig_chunk",
            "parent_id": "p_fig",
            "type": "figure",
            "role": "context",
            "text": "Diagram showing the agent-environment interaction loop with actions, states, and rewards.",
            "chunk": {
                "metadata": {
                    "chunk_id": "fig_chunk",
                    "parent_id": "p_fig",
                    "chapter_no": 3,
                    "section_no": "3.1",
                    "section_title": "The Agent-Environment Interface",
                    "min_page_no": 48,
                    "max_page_no": 48,
                    "chunk_type": "figure",
                    "figure_info": {
                        "label": "Figure 3.1",
                        "caption": "The agent-environment interaction in a Markov decision process.",
                    },
                }
            },
        }
    ]


@pytest.fixture
def mock_equation_result() -> List[Dict[str, Any]]:
    return [
        {
            "chunk_id": "eq_chunk",
            "parent_id": "p_eq",
            "type": "formula",
            "role": "context",
            "text": "The Bellman equation for v_pi: v_pi(s) = sum_a pi(a|s) sum_{s',r} p(s',r|s,a)[r + gamma * v_pi(s')].",
            "chunk": {
                "metadata": {
                    "chunk_id": "eq_chunk",
                    "parent_id": "p_eq",
                    "chapter_no": 3,
                    "section_no": "3.5",
                    "section_title": "Bellman Equations",
                    "min_page_no": 59,
                    "max_page_no": 60,
                    "chunk_type": "formula",
                    "formula_info": {
                        "equation_number": "3.14",
                    },
                }
            },
        }
    ]


# ---------------------------------------------------------------------------
# Test Scenarios
# ---------------------------------------------------------------------------

class TestRAGPipeline:

    def test_1_normal_factual_question(self, mock_retrieved_results):
        """1. Normal factual question returns grounded answer with valid source metadata."""
        mock_llm = MagicMock()
        mock_response = MagicMock()
        mock_response.content = "Reinforcement learning maps situations to actions to maximize reward [S1]."
        mock_llm.invoke.return_value = mock_response

        generator = RAGGenerator(llm=mock_llm)
        res = generator.generate("What is reinforcement learning?", mock_retrieved_results)

        assert res["status"] == "success"
        assert "[S1]" in res["answer"]
        assert len(res["sources"]) == 2
        assert res["sources"][0]["chapter_no"] == 1
        assert res["sources"][0]["section_no"] == "1.1"

    def test_2_question_requiring_multiple_passages(self, mock_retrieved_results):
        """2. Question requiring multiple passages preserves and cites multiple sources."""
        mock_llm = MagicMock()
        mock_response = MagicMock()
        mock_response.content = "RL maximizes reward [S1] through an agent-environment interface [S2]."
        mock_llm.invoke.return_value = mock_response

        generator = RAGGenerator(llm=mock_llm)
        res = generator.generate("How does RL operate across time?", mock_retrieved_results)

        assert res["status"] == "success"
        assert "[S1]" in res["answer"] and "[S2]" in res["answer"]
        assert len(res["sources"]) == 2
        assert res["sources"][0]["label"] == "[S1]"
        assert res["sources"][1]["label"] == "[S2]"

    def test_3_mathematical_equation_question(self, mock_equation_result):
        """3. Mathematical/equation question preserves formula metadata and equation numbers."""
        mock_llm = MagicMock()
        mock_response = MagicMock()
        mock_response.content = "The Bellman equation expresses the value of a state in terms of expected successor states [S1]."
        mock_llm.invoke.return_value = mock_response

        generator = RAGGenerator(llm=mock_llm)
        res = generator.generate("What is the Bellman equation?", mock_equation_result)

        assert res["status"] == "success"
        assert "Equation Number: (3.14)" in res["context"]
        assert "formula" in res["sources"][0]["chunk_type"]

    def test_4_question_about_a_figure(self, mock_figure_result):
        """4. Question about a figure preserves figure labels and captions."""
        mock_llm = MagicMock()
        mock_response = MagicMock()
        mock_response.content = "Figure 3.1 illustrates the agent-environment interaction loop [S1]."
        mock_llm.invoke.return_value = mock_response

        generator = RAGGenerator(llm=mock_llm)
        res = generator.generate("Describe Figure 3.1", mock_figure_result)

        assert res["status"] == "success"
        assert "Figure Info: Figure 3.1" in res["context"]
        assert res["sources"][0]["chunk_type"] == "figure"

    def test_5_insufficient_evidence_question(self, mock_retrieved_results):
        """5. Insufficient-evidence question triggers strict abstention response."""
        mock_llm = MagicMock()
        mock_response = MagicMock()
        mock_response.content = "I couldn't find this in the textbook."
        mock_llm.invoke.return_value = mock_response

        generator = RAGGenerator(llm=mock_llm)
        res = generator.generate("What does Sutton say about quantum neural networks?", mock_retrieved_results)

        assert res["status"] == "abstained"
        assert "couldn't find this in the textbook" in res["answer"].lower()

    def test_6_empty_retrieval(self):
        """6. Empty retrieval returns immediate abstention without calling LLM."""
        mock_llm = MagicMock()
        generator = RAGGenerator(llm=mock_llm)
        res = generator.generate("Any question", [])

        assert res["status"] == "abstained"
        assert res["answer"] == "I couldn't find this in the textbook."
        assert not mock_llm.invoke.called

    def test_7_citation_correctness(self):
        """7. Citation guardrail validates chapter and page metadata and strips hallucinations."""
        sources = [
            {"chapter_no": 3, "min_page_no": 47, "max_page_no": 50},
        ]
        # Valid citation within scope
        valid_answer = "The agent interacts with the environment [Chapter 3, p. 48]."
        checked_valid = apply_citation_guardrail(valid_answer, sources)
        assert "[Chapter 3, p. 48]" in checked_valid

        # Hallucinated citation outside retrieved scope
        hallucinated_answer = "Policy gradient is discussed in [Chapter 13, p. 320]."
        checked_hallucinated = apply_citation_guardrail(hallucinated_answer, sources)
        assert "[Chapter 13, p. 320]" not in checked_hallucinated

    def test_8_context_token_budget_enforcement(self, mock_retrieved_results):
        """8. Context token-budget enforcement truncates when limit is exceeded."""
        # Restrictive budget: 20 words max
        assembler = ContextAssembler(max_words=20, max_tokens=25)
        assembled = assembler.assemble(mock_retrieved_results)

        assert assembled.is_truncated is True
        assert len(assembled.sources) == 1  # Only first passage fits in 20 words
        assert assembled.total_words <= 25

    def test_9_ollama_unavailable_graceful_handling(self, mock_retrieved_results):
        """9. Ollama connection error is caught gracefully without an unhandled crash."""
        mock_llm = MagicMock()
        mock_llm.invoke.side_effect = ConnectionRefusedError("Connection refused at http://localhost:11434")

        generator = RAGGenerator(llm=mock_llm)
        res = generator.generate("What is dynamic programming?", mock_retrieved_results)

        assert res["status"] == "llm_error"
        assert "unavailable" in res["answer"].lower()
        assert res["error"] is not None

    def test_10_config_wiring_prompt_and_context_assembler(self, mock_retrieved_results):
        """10. Changing ANSWER_PROMPT, CONTEXT_ORDER, and MAX_PARENTS in config changes prompt and context."""
        mock_llm = MagicMock()
        mock_response = MagicMock()
        mock_response.content = "Custom grounded reply [S1]."
        mock_llm.invoke.return_value = mock_response

        custom_cfg = {
            "LLM_MODEL": "gemma3:4b",
            "ANSWER_PROMPT": "CUSTOM_HEADER\n{context}\nQ={question}\nA:",
            "CONTEXT_ORDER": "document",
            "MAX_PARENTS": 1,
            "MAX_CONTEXT_WORDS": 2800,
            "NUM_CTX": 8192,
        }
        # Reversed order (p2 chapter 3 before p1 chapter 1) -> document sort puts chapter 1 first, MAX_PARENTS=1 keeps only chapter 1
        reversed_results = [mock_retrieved_results[1], mock_retrieved_results[0]]

        generator = RAGGenerator(llm=mock_llm, config=custom_cfg)
        res = generator.generate("What is RL?", reversed_results)

        invoked_msg = mock_llm.invoke.call_args[0][0][0].content
        assert invoked_msg.startswith("CUSTOM_HEADER\n")
        assert len(res["sources"]) == 1
        assert res["sources"][0]["chapter_no"] == 1

    def test_11_pipeline_forwards_order_by_and_max_parents(self, mock_retrieved_results):
        """11. RAGPipeline forwards CONTEXT_ORDER and MAX_PARENTS from config into ContextAssembler."""
        cfg = {
            "PATHS": {"chunks": "data/chunks.jsonl", "parents": "data/parents.json", "chroma": "data/chroma_v2"},
            "TOP_K": 4,
            "RETRIEVAL_MODE": "dense",
            "CONTEXT_ORDER": "document",
            "MAX_PARENTS": 1,
            "MAX_CONTEXT_WORDS": 2800,
            "NUM_CTX": 8192,
            "LLM_MODEL": "gemma3:4b",
            "ANSWER_PROMPT": "PIPE_PROMPT\n{context}\n{question}",
        }
        mock_llm = MagicMock()
        with patch("src.rag.pipeline.DenseRetriever") as mock_ret_cls:
            pipeline = RAGPipeline(config=cfg, llm=mock_llm)
        assert pipeline.context_assembler.order_by == "document"
        assert pipeline.context_assembler.max_parents == 1
        assert mock_ret_cls.called

    def test_12_verifier_catches_orphan_example_confabulation_and_repairs_once(self):
        """12. Selective verifier triggers on missing Example body / novel entity claims and repairs in 1 pass."""
        sources = [
            {
                "label": "[S1]",
                "header": "Chapter 4, Section 4.4 Value Iteration, p. 98 | text",
                "chapter_no": 4,
                "section_no": "4.4",
                "section_title": "4.4 Value Iteration",
                "min_page_no": 98,
                "max_page_no": 100,
                "text": "Value iteration performs one sweep of policy evaluation and improvement. Example 4.3: Gambler's Problem",
            }
        ]
        question = "How does value iteration simplify policy iteration, and what are the states in Gambler's Problem (Example 4.3)?"
        confab_draft = (
            "Value iteration combines one sweep of evaluation and improvement [S1]. "
            "In Gambler's Problem, states are the number of cars at location one and two."
        )
        audit = audit_generation(question, confab_draft, sources)
        assert audit["triggered"] is True
        assert any("example 4.3" in r for r in audit["missing_from_context"])

        mock_llm = MagicMock()
        r1 = MagicMock()
        r1.content = "Here is a breakdown:\n\n" + confab_draft
        r2 = MagicMock()
        r2.content = (
            "Value iteration combines one sweep of evaluation and improvement [S1]. "
            "The retrieved context does not describe the states of Example 4.3 (Gambler's Problem)."
        )
        mock_llm.invoke.side_effect = [r1, r2]

        cfg = {
            "LLM_MODEL": "gemma3:4b",
            "ANSWER_PROMPT": "PROMPT\n{context}\n{question}",
            "MAX_PARENTS": 5,
            "MAX_CONTEXT_WORDS": 3400,
            "NUM_CTX": 8192,
            "VERIFIER_ENABLED": True,
            "VERIFIER_MAX_REPAIRS": 1,
        }
        gen = RAGGenerator(llm=mock_llm, config=cfg)
        res = gen.generate(question, [{"parent_id": "p95", "text": sources[0]["text"], "chunk": {"metadata": sources[0]}}])
        assert res["verification"]["triggered"] is True
        assert res["verification"]["repaired"] is True
        assert mock_llm.invoke.call_count == 2
        assert "number of cars" not in res["answer"]
        assert not res["answer"].startswith("Here is a breakdown")

    def test_13_verifier_skips_clean_paraphrase_and_initialisms(self, mock_retrieved_results):
        """13. Clean RL initialisms and grounded answers trigger zero extra verifier LLM calls."""
        assert strip_robotic_preambles("Based on the provided context, RL maximizes reward.") == "RL maximizes reward."
        assert strip_robotic_preambles("Here is a breakdown:\n\nRL maximizes reward.") == "RL maximizes reward."
        sources = [
            {
                "label": "[S1]",
                "header": "Chapter 1, p. 1 | text",
                "text": "Reinforcement learning maximizes numerical reward via sequential actions.",
            }
        ]
        audit = audit_generation("How does RL maximize numerical reward?", "RL maximizes reward through sequential actions [S1].", sources)
        assert audit["triggered"] is False

    def test_14_abstention_gate_blocks_low_ce_and_low_cov_without_llm_call(self):
        """14. Low CE and low IDF query coverage triggers immediate abstention with zero LLM calls."""
        mock_llm = MagicMock()
        cfg = {
            "PATHS": {"chunks": "data/chunks.jsonl", "parents": "data/parents.json", "chroma": "data/chroma_v2"},
            "TOP_K": 4,
            "RETRIEVAL_MODE": "hybrid",
            "ABSTENTION_GATE_ENABLED": True,
            "ABSTENTION_CE_MAX_THRESHOLD": -3.5,
            "ABSTENTION_COV_IDF_THRESHOLD": 0.45,
            "MAX_PARENTS": 5,
            "MAX_CONTEXT_WORDS": 3400,
            "NUM_CTX": 8192,
            "LLM_MODEL": "gemma3:4b",
        }
        retrieved = [
            {
                "chunk_id": "c1",
                "parent_id": "p1",
                "text": "Out of domain text about databases.",
                "retrieval_confidence": {
                    "max_ce": -5.30,
                    "cov_idf_top5": 0.27,
                    "top1_dense": 0.58,
                    "top1_bm25": 8.0,
                    "top1_rrf": 0.02,
                    "has_labels": False,
                    "reranked": True,
                },
            }
        ]
        with patch("src.rag.pipeline.DenseRetriever") as mock_ret_cls:
            mock_ret = MagicMock()
            mock_ret.retrieve.return_value = retrieved
            mock_ret_cls.return_value = mock_ret

            pipeline = RAGPipeline(config=cfg, llm=mock_llm)
            res = pipeline.query("Explain Soft Actor Critic (SAC) algorithm")

        assert res["status"] == "abstained"
        assert res["answer"] == "I couldn't find this in the textbook."
        assert res["sources"] == []
        assert res["contexts"] == []
        assert res["abstention_gate"]["abstain"] is True
        assert res["abstention_gate"]["reason"] == "low_ce_and_low_cov_idf"
        assert mock_llm.invoke.call_count == 0

    def test_15_abstention_gate_allows_low_ce_when_cov_idf_high(self):
        """15. Suspiciously low CE is allowed through when IDF query coverage is high."""
        mock_llm = MagicMock()
        mock_resp = MagicMock()
        mock_resp.content = "Answer discussing formula [S1]."
        mock_llm.invoke.return_value = mock_resp

        cfg = {
            "PATHS": {"chunks": "data/chunks.jsonl", "parents": "data/parents.json", "chroma": "data/chroma_v2"},
            "TOP_K": 4,
            "RETRIEVAL_MODE": "hybrid",
            "ABSTENTION_GATE_ENABLED": True,
            "ABSTENTION_CE_MAX_THRESHOLD": -3.5,
            "ABSTENTION_COV_IDF_THRESHOLD": 0.45,
            "MAX_PARENTS": 5,
            "MAX_CONTEXT_WORDS": 3400,
            "NUM_CTX": 8192,
            "LLM_MODEL": "gemma3:4b",
        }
        retrieved = [
            {
                "chunk_id": "c1",
                "parent_id": "p1",
                "text": "Discussion of tabular solution methods.",
                "retrieval_confidence": {
                    "max_ce": -6.79,
                    "cov_idf_top5": 1.00,
                    "top1_dense": 0.65,
                    "top1_bm25": 15.0,
                    "top1_rrf": 0.03,
                    "has_labels": False,
                    "reranked": True,
                },
            }
        ]
        with patch("src.rag.pipeline.DenseRetriever") as mock_ret_cls:
            mock_ret = MagicMock()
            mock_ret.retrieve.return_value = retrieved
            mock_ret_cls.return_value = mock_ret

            pipeline = RAGPipeline(config=cfg, llm=mock_llm)
            res = pipeline.query("Tabular methods in reinforcement learning")

        assert res["status"] == "success"
        assert res["abstention_gate"]["abstain"] is False
        assert res["abstention_gate"]["reason"] == "passed_ce_gate"
        assert mock_llm.invoke.call_count == 1

    def test_16_abstention_gate_allows_low_cov_when_ce_high(self):
        """16. Low IDF coverage is allowed through when CrossEncoder score is comfortably high."""
        mock_llm = MagicMock()
        mock_resp = MagicMock()
        mock_resp.content = "Answer discussing math symbols [S1]."
        mock_llm.invoke.return_value = mock_resp

        cfg = {
            "PATHS": {"chunks": "data/chunks.jsonl", "parents": "data/parents.json", "chroma": "data/chroma_v2"},
            "TOP_K": 4,
            "RETRIEVAL_MODE": "hybrid",
            "ABSTENTION_GATE_ENABLED": True,
            "MAX_PARENTS": 5,
            "MAX_CONTEXT_WORDS": 3400,
            "NUM_CTX": 8192,
            "LLM_MODEL": "gemma3:4b",
        }
        retrieved = [
            {
                "chunk_id": "c1",
                "parent_id": "p1",
                "text": "Math formula definition.",
                "retrieval_confidence": {
                    "max_ce": 0.49,
                    "cov_idf_top5": 0.20,
                    "has_labels": False,
                },
            }
        ]
        with patch("src.rag.pipeline.DenseRetriever") as mock_ret_cls:
            mock_ret = MagicMock()
            mock_ret.retrieve.return_value = retrieved
            mock_ret_cls.return_value = mock_ret

            pipeline = RAGPipeline(config=cfg, llm=mock_llm)
            res = pipeline.query("What does symbol lambda denote?")

        assert res["status"] == "success"
        assert res["abstention_gate"]["abstain"] is False
        assert mock_llm.invoke.call_count == 1

    def test_17_abstention_gate_skips_when_explicit_label_matched(self):
        """17. Explicit figure/table/equation label matches bypass the confidence abstention gate."""
        mock_llm = MagicMock()
        mock_resp = MagicMock()
        mock_resp.content = "Figure 3.1 shows the MDP loop [S1]."
        mock_llm.invoke.return_value = mock_resp

        cfg = {
            "PATHS": {"chunks": "data/chunks.jsonl", "parents": "data/parents.json", "chroma": "data/chroma_v2"},
            "ABSTENTION_GATE_ENABLED": True,
            "ABSTENTION_SKIP_WHEN_LABEL_MATCH": True,
            "ABSTENTION_CE_MAX_THRESHOLD": -3.5,
            "MAX_PARENTS": 5,
            "MAX_CONTEXT_WORDS": 3400,
            "NUM_CTX": 8192,
            "LLM_MODEL": "gemma3:4b",
        }
        retrieved = [
            {
                "chunk_id": "fig_chunk",
                "parent_id": "p_fig",
                "text": "Figure 3.1 diagram.",
                "retrieval_confidence": {
                    "max_ce": -3.90,
                    "cov_idf_top5": 0.15,
                    "has_labels": True,
                },
            }
        ]
        with patch("src.rag.pipeline.DenseRetriever") as mock_ret_cls:
            mock_ret = MagicMock()
            mock_ret.retrieve.return_value = retrieved
            mock_ret_cls.return_value = mock_ret

            pipeline = RAGPipeline(config=cfg, llm=mock_llm)
            res = pipeline.query("Explain Figure 3.1")

        assert res["abstention_gate"]["abstain"] is False
        assert res["abstention_gate"]["reason"] == "explicit_label_match"
        assert mock_llm.invoke.call_count == 1

    def test_18_abstention_gate_fallback_without_cross_encoder(self):
        """18. Fallback gate with max_ce=None uses top1_dense and cov_idf conjunction."""
        from src.rag.generation.abstention import evaluate_abstention_gate

        cfg = {
            "ABSTENTION_GATE_ENABLED": True,
            "ABSTENTION_DENSE_THRESHOLD": 0.675,
            "ABSTENTION_COV_IDF_THRESHOLD": 0.45,
        }

        # Case A: both dense and cov below threshold -> abstain
        res_a = evaluate_abstention_gate(
            "Unknown question",
            [{"parent_id": "p1", "retrieval_confidence": {"max_ce": None, "top1_dense": 0.63, "cov_idf_top5": 0.25}}],
            cfg,
        )
        assert res_a["abstain"] is True
        assert res_a["reason"] == "low_dense_and_low_cov_idf"

        # Case B: high dense, low cov -> pass
        res_b = evaluate_abstention_gate(
            "Dense hit question",
            [{"parent_id": "p1", "retrieval_confidence": {"max_ce": None, "top1_dense": 0.72, "cov_idf_top5": 0.25}}],
            cfg,
        )
        assert res_b["abstain"] is False
        assert res_b["reason"] == "passed_dense_gate"

        # Case C: low dense, high cov -> pass
        res_c = evaluate_abstention_gate(
            "Cov hit question",
            [{"parent_id": "p1", "retrieval_confidence": {"max_ce": None, "top1_dense": 0.63, "cov_idf_top5": 0.60}}],
            cfg,
        )
        assert res_c["abstain"] is False
        assert res_c["reason"] == "passed_dense_gate"

    def test_19_abstention_gate_disabled_or_missing_metadata_passthrough(self):
        """19. Disabled gate or mock dicts without retrieval_confidence pass through safely."""
        from src.rag.generation.abstention import evaluate_abstention_gate

        # Gate disabled -> pass
        res_dis = evaluate_abstention_gate(
            "Query",
            [{"parent_id": "p1", "retrieval_confidence": {"max_ce": -9.9, "cov_idf_top5": 0.01}}],
            {"ABSTENTION_GATE_ENABLED": False},
        )
        assert res_dis["abstain"] is False
        assert res_dis["reason"] == "gate_disabled"

        # Missing retrieval_confidence -> pass
        res_miss = evaluate_abstention_gate(
            "Query",
            [{"parent_id": "p1", "text": "Bare passage"}],
            {"ABSTENTION_GATE_ENABLED": True},
        )
        assert res_miss["abstain"] is False
        assert res_miss["reason"] == "missing_retrieval_confidence"

    def test_20_abstention_gate_empty_query_tokens_safe(self):
        """20. Empty query tokens evaluate cov_idf=1.0 to avoid false refusals on pure symbols."""
        from src.rag.generation.abstention import compute_cov_idf, evaluate_abstention_gate

        parents = [{"text": "Equations and symbols in chapter 3."}]
        cov = compute_cov_idf("??? ... ---", parents)
        assert cov == 1.0

        decision = evaluate_abstention_gate(
            "??? ... ---",
            [{"parent_id": "p1", "retrieval_confidence": {"max_ce": -4.0, "cov_idf_top5": cov}}],
            {"ABSTENTION_GATE_ENABLED": True, "ABSTENTION_CE_MAX_THRESHOLD": -3.5, "ABSTENTION_COV_IDF_THRESHOLD": 0.45},
        )
        assert decision["abstain"] is False

    def test_21_pipeline_mode_forwarding_and_abstention_fields(self):
        """21. RAGPipeline forwards mode parameter to retriever and records retrieval_mode."""
        mock_llm = MagicMock()
        mock_resp = MagicMock()
        mock_resp.content = "Answer text [S1]."
        mock_llm.invoke.return_value = mock_resp

        cfg = {
            "PATHS": {"chunks": "data/chunks.jsonl", "parents": "data/parents.json", "chroma": "data/chroma_v2"},
            "TOP_K": 3,
            "RETRIEVAL_MODE": "hybrid",
            "LLM_MODEL": "gemma3:4b",
        }
        with patch("src.rag.pipeline.DenseRetriever") as mock_ret_cls:
            mock_ret = MagicMock()
            mock_ret.retrieve.return_value = [
                {"parent_id": "p1", "text": "Sample text", "chunk": {"metadata": {"parent_id": "p1"}}}
            ]
            mock_ret_cls.return_value = mock_ret

            pipeline = RAGPipeline(config=cfg, llm=mock_llm)
            res = pipeline.query("Explain Q-learning", mode="dense")

        mock_ret.retrieve.assert_called_once_with(
            "Explain Q-learning",
            k=3,
            chapter_no=None,
            page_no=None,
            mode="dense",
        )
        assert res["retrieval_mode"] == "dense"
        assert "abstention_gate" in res
        assert "contexts" in res

    def test_22_cli_search_and_evaluate_output_metadata_and_mode(self, tmp_path, capsys):
        """22. main.py cli_search and cli_evaluate report active mode and parent metadata."""
        from types import SimpleNamespace
        import main

        parent_hit = {
            "parent_id": "SuttonBartoIPRLBook2ndEd-parent-0124",
            "text": "Temporal-difference learning combines Monte Carlo and DP ideas.",
            "metadata": {
                "chunk_type": "parent",
                "chapter_no": 6,
                "min_page_no": 119,
                "max_page_no": 121,
            },
        }
        mock_cfg = {
            "RETRIEVAL_MODE": "hybrid",
            "PATHS": {
                "chunks": "data/chunks.jsonl",
                "parents": "data/parents.json",
                "chroma": "data/chroma_v2",
            },
        }
        mock_ret = MagicMock()
        mock_ret.retrieve.return_value = [parent_hit]

        bench_path = tmp_path / "bench.json"
        bench_path.write_text(
            json.dumps([{"question_id": "q1", "question": "What is TD learning?"}]),
            encoding="utf-8",
        )
        out_path = tmp_path / "eval_report.json"

        with (
            patch("main.load_config", return_value=mock_cfg),
            patch("main.DenseRetriever", return_value=mock_ret),
            patch("main.evaluate_chunk", return_value=("relevant", "matched")),
            patch("main.compute_retrieval_metrics", return_value={"hit@5": 1.0}),
        ):
            main.cli_search(SimpleNamespace(query="What is TD learning?", k=5))
            main.cli_evaluate(
                SimpleNamespace(
                    benchmark=str(bench_path),
                    k=5,
                    output=str(out_path),
                    relevance="strict",
                )
            )

        captured = capsys.readouterr().out
        assert "=== Top 1 Hybrid Results for: 'What is TD learning?' ===" in captured
        assert "[1] SuttonBartoIPRLBook2ndEd-parent-0124 | Type: parent | Ch: 6 | Pages: 119-121" in captured
        assert "OVERALL HYBRID RETRIEVAL METRICS (K=5):" in captured

        saved = json.loads(out_path.read_text(encoding="utf-8"))
        assert saved["retrieval_mode"] == "hybrid"
        assert saved["total_questions"] == 1
