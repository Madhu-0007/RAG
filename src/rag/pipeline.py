"""
pipeline.py — Unified End-to-End Production RAG Pipeline.

Pipeline:
  User Question
    → Scope Detection (optional chapter/page scope in question)
    → Query Decomposition & Hybrid Retrieval (Dense + BM25 + RRF + Rerank + Parent Expansion)
    → Context Assembly (deduplication, budget limit, parent preservation)
    → Abstention Gate & Grounded Generation (Gemma 3 4B via Ollama)
    → Claim-Level Verification & Source Citations
"""

from __future__ import annotations

import logging
import time
from typing import Any, Dict, Optional

from src.rag.config import Config, load_config
from src.rag.generation.abstention import evaluate_abstention_gate
from src.rag.generation.context_assembler import ContextAssembler
from src.rag.generation.generator import RAGGenerator, detect_scope, format_sources
from src.rag.retrieval.dense import DenseRetriever

logger = logging.getLogger(__name__)


class RAGPipeline:
    """
    End-to-end production RAG Pipeline for the Sutton & Barto Reinforcement Learning textbook.
    Utilizes dense vector similarity search with parent-chunk expansion and citation-grounded generation.
    """

    def __init__(
        self,
        config: Optional[Config | Dict[str, Any]] = None,
        k: Optional[int] = None,
        llm: Optional[Any] = None,
        retrieval_mode: Optional[str] = None,
        retriever: Optional[Any] = None,
    ):
        self.config = config or load_config()
        raw = self.config.raw if hasattr(self.config, "raw") else self.config
        self.k = k if k is not None else int(raw.get("TOP_K", 5))
        self.retrieval_mode = retrieval_mode or raw.get("RETRIEVAL_MODE", "hybrid")

        self.retriever = (
            retriever
            if retriever is not None
            else DenseRetriever(self.config, mode=self.retrieval_mode)
        )
        self.context_assembler = ContextAssembler(
            max_words=raw.get("MAX_CONTEXT_WORDS", 3600),
            max_tokens=int(raw.get("NUM_CTX", 8192) * 0.65),
            order_by=raw.get("CONTEXT_ORDER", "relevance"),
            max_parents=raw.get("MAX_PARENTS", 5),
        )
        self.generator = RAGGenerator(
            llm=llm,
            config=self.config,
            context_assembler=self.context_assembler,
        )

    def query(
        self,
        question: str,
        k: Optional[int] = None,
        chapter_no: Optional[int] = None,
        page_no: Optional[int] = None,
        mode: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Execute end-to-end query answering."""
        t0 = time.perf_counter()
        active_k = k if k is not None else self.k
        active_mode = mode or self.retrieval_mode

        detected_ch, detected_pg = detect_scope(question)
        final_ch = chapter_no if chapter_no is not None else detected_ch
        final_pg = page_no if page_no is not None else detected_pg

        t_ret_start = time.perf_counter()
        retrieved_results = self.retriever.retrieve(
            question,
            k=active_k,
            chapter_no=final_ch,
            page_no=final_pg,
            mode=mode,
        )
        t_ret_end = time.perf_counter()
        retrieval_ms = (t_ret_end - t_ret_start) * 1000.0

        abstention_gate = evaluate_abstention_gate(question, retrieved_results, self.config)
        if abstention_gate.get("abstain"):
            total_ms = (time.perf_counter() - t0) * 1000.0
            return {
                "question": question,
                "answer": "I couldn't find this in the textbook.",
                "raw_answer": "I couldn't find this in the textbook.",
                "context": "",
                "sources": [],
                "sources_text": "",
                "contexts": [],
                "status": "abstained",
                "error": None,
                "retrieval_mode": active_mode,
                "scope": {"chapter_no": final_ch, "page_no": final_pg},
                "retrieved_count": len(retrieved_results),
                "retrieval_latency_ms": round(retrieval_ms, 2),
                "generation_latency_ms": 0.0,
                "total_latency_ms": round(total_ms, 2),
                "verification": {"triggered": False, "reasons": [], "repaired": False},
                "abstention_gate": abstention_gate,
            }

        t_gen_start = time.perf_counter()
        gen_result = self.generator.generate(question, retrieved_results)
        t_gen_end = time.perf_counter()
        generation_ms = (t_gen_end - t_gen_start) * 1000.0

        total_ms = (time.perf_counter() - t0) * 1000.0
        sources_text = format_sources(gen_result.get("sources", []))

        return {
            "question": question,
            "answer": gen_result["answer"],
            "raw_answer": gen_result.get("raw_answer", ""),
            "context": gen_result.get("context", ""),
            "sources": gen_result.get("sources", []),
            "sources_text": sources_text,
            "contexts": [s["text"] for s in gen_result.get("sources", []) if isinstance(s, dict) and "text" in s],
            "status": gen_result.get("status", "success"),
            "error": gen_result.get("error"),
            "retrieval_mode": active_mode,
            "scope": {"chapter_no": final_ch, "page_no": final_pg},
            "retrieved_count": len(retrieved_results),
            "retrieval_latency_ms": round(retrieval_ms, 2),
            "generation_latency_ms": round(generation_ms, 2),
            "total_latency_ms": round(total_ms, 2),
            "verification": gen_result.get("verification"),
            "abstention_gate": abstention_gate,
        }
