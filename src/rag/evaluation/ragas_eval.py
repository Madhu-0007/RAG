"""
ragas_eval.py — Modular RAGAS integration and evaluation module for textbook RAG.

Provides:
  1. Read-only extraction of benchmark questions and parent-ground-truth contexts.
  2. End-to-end dataset generation using RAGPipeline (user_input, response, retrieved_contexts, reference, reference_contexts).
  3. Execution of the 5 core RAGAS metrics:
     - Faithfulness
     - Answer Relevancy
     - Context Precision
     - Context Recall
     - Answer Correctness
  4. Robust failure handling, per-question tracking, and separate artifact serialization.
"""

from __future__ import annotations

import argparse
import datetime
import json
import logging
import math
import os
from pathlib import Path
import random
import re
import shutil
import sys
import time
import urllib.request
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from datasets import Dataset
import ragas
from ragas import evaluate
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.llms import LangchainLLMWrapper
from ragas.metrics import (
    answer_correctness,
    answer_relevancy,
    context_precision,
    context_recall,
    faithfulness,
)
from ragas.run_config import RunConfig

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_ollama import ChatOllama

from src.rag.pipeline import RAGPipeline

logger = logging.getLogger(__name__)

DEFAULT_RAGAS_LLM = "llama3.1:latest"
DEFAULT_RAGAS_EMBEDDINGS = "BAAI/bge-small-en-v1.5"
DEFAULT_GENERATOR_MODEL = "gemma3:4b"
DEFAULT_OLLAMA_HOST = "http://127.0.0.1:11434"
RAGAS_METRIC_NAMES = (
    "faithfulness",
    "answer_relevancy",
    "context_precision",
    "context_recall",
    "answer_correctness",
)
DEICTIC_DEV_IDS = frozenset({
    "097a45aa",
    "0614f8c9",
    "bd35cbb3",
    "e1818985_759e",
    "e1818985_1bb1",
})


def clean_response_text(text: str) -> str:
    """Clean citation tags, dangling lead-ins, HTML tags, and markdown formatting."""
    repo_root = str(Path(__file__).resolve().parents[3])
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)
    from eval_ragas_50 import clean_response_text as _clean_response_text

    return _clean_response_text(text)


def unload_ollama_model(
    model: str,
    host: str = DEFAULT_OLLAMA_HOST,
    timeout: float = 5.0,
) -> bool:
    """Ask Ollama to unload a model cleanly via keep_alive=0 without raising on connection errors."""
    try:
        url = host.rstrip("/") + "/api/generate"
        payload = json.dumps({"model": model, "keep_alive": 0}).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            resp.read()
        logger.info("Unloaded Ollama model '%s'", model)
        return True
    except Exception as exc:
        logger.debug("Could not unload Ollama model '%s': %s", model, exc)
        return False


def build_evaluator_llm(
    model: str = DEFAULT_RAGAS_LLM,
    host: str = DEFAULT_OLLAMA_HOST,
    temperature: float = 0.0,
    num_ctx: int = 8192,
    format: Optional[str] = "json",
    seed: int = 42,
) -> LangchainLLMWrapper:
    """Instantiate LangchainLLMWrapper for RAGAS metrics using local ChatOllama."""
    chat = ChatOllama(
        model=model,
        base_url=host,
        temperature=temperature,
        seed=seed,
        num_ctx=num_ctx,
        format=format,
    )
    return LangchainLLMWrapper(chat)


def build_evaluator_embeddings(
    model_name: str = DEFAULT_RAGAS_EMBEDDINGS,
    normalize_embeddings: bool = True,
    device: str = "cpu",
) -> LangchainEmbeddingsWrapper:
    """Instantiate LangchainEmbeddingsWrapper for RAGAS metrics using normalized HuggingFace embeddings."""
    hf = HuggingFaceEmbeddings(
        model_name=model_name,
        model_kwargs={"device": device},
        encode_kwargs={"normalize_embeddings": normalize_embeddings},
    )
    return LangchainEmbeddingsWrapper(hf)


def _extract_llm_model_name(eval_llm: Any, fallback: str = DEFAULT_RAGAS_LLM) -> str:
    """Dynamically extract the LLM model identifier from a RAGAS/LangChain wrapper."""
    for candidate in (
        getattr(eval_llm, "model", None),
        getattr(eval_llm, "model_name", None),
        getattr(getattr(eval_llm, "langchain_llm", None), "model", None),
        getattr(getattr(eval_llm, "langchain_llm", None), "model_name", None),
    ):
        if isinstance(candidate, str) and candidate.strip():
            return candidate.strip()
    return fallback


def _extract_embedding_model_name(
    eval_emb: Any,
    fallback: str = DEFAULT_RAGAS_EMBEDDINGS,
) -> str:
    """Dynamically extract the embedding model identifier from a RAGAS/LangChain wrapper."""
    for candidate in (
        getattr(eval_emb, "model_name", None),
        getattr(eval_emb, "model", None),
        getattr(getattr(eval_emb, "embeddings", None), "model_name", None),
        getattr(getattr(eval_emb, "embeddings", None), "model", None),
    ):
        if isinstance(candidate, str) and candidate.strip():
            return candidate.strip()
    return fallback


def _safe_metric_float(value: Any) -> Optional[float]:
    """Convert metric value to rounded float or None if missing/NaN/non-finite."""
    if value is None or isinstance(value, bool):
        return None
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    return round(num, 4) if math.isfinite(num) else None


def bootstrap_ci(
    values: Sequence[Optional[float]],
    n_resamples: int = 2000,
    seed: int = 42,
) -> Optional[Dict[str, Any]]:
    """Compute 95% bootstrap confidence interval for non-null finite metric values."""
    clean_vals = [
        float(v)
        for v in values
        if v is not None and not isinstance(v, bool) and math.isfinite(float(v))
    ]
    if not clean_vals:
        return None
    arr = np.asarray(clean_vals, dtype=np.float64)
    n = len(arr)
    if n == 1:
        val = round(float(arr[0]), 4)
        return {"mean": val, "ci95": [val, val], "n": 1, "ci_method": "bootstrap"}

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_resamples, n))
    means = arr[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {
        "mean": round(float(arr.mean()), 4),
        "ci95": [round(float(lo), 4), round(float(hi), 4)],
        "n": n,
        "ci_method": "bootstrap",
    }


def clean_section_title(s: Optional[str]) -> str:
    """Normalize markdown and strip formatting from section titles."""
    if not s:
        return ""
    return re.sub(r"[\*_]", "", s).strip()


def extract_section_prefix(s: Optional[str]) -> Optional[str]:
    """Extract section number prefix like '1.1', '2.1', '13.4'."""
    clean = clean_section_title(s)
    m = re.match(r"^(\d+\.\d+)", clean)
    return m.group(1) if m else None


def resolve_reference_contexts(
    gold: Dict[str, Any],
    parents_by_coord: Dict[Tuple[int, str], List[Dict[str, Any]]],
    parents_by_id: Dict[str, Dict[str, Any]],
    parents_corpus: Optional[List[Dict[str, Any]]] = None,
    allow_fallback: bool = False,
    fallback_text: str = "",
    return_metadata: bool = False,
) -> Union[List[str], Tuple[List[str], bool, str]]:
    """
    Look up ground-truth passage texts for a gold coordinate from parents corpus without modifying corpus.

    Supports:
      - chapter_no (int) or chapter
      - section_title (str with markdown) or section number
      - printed_page refinement
      - parent_id direct lookup

    Does not silently substitute expected answer as source passage unless allow_fallback=True.
    """
    contexts: List[str] = []
    gold_ch = gold.get("chapter_no") if gold.get("chapter_no") is not None else gold.get("chapter")
    gold_sec = str(gold.get("section_title") or gold.get("section") or "").strip()
    gold_pid = gold.get("parent_id")
    gold_page = gold.get("printed_page")

    # 1. Direct parent_id lookup
    if gold_pid and gold_pid in parents_by_id:
        p_text = parents_by_id[gold_pid].get("text", "").strip()
        if p_text:
            if return_metadata:
                return [p_text], True, f"resolved_by_parent_id:{gold_pid}"
            return [p_text]

    # 2. Coordinate lookup by (chapter, section)
    matches: List[Dict[str, Any]] = []
    if gold_ch is not None and gold_sec:
        try:
            ch_int = int(gold_ch)
            sec_clean = clean_section_title(gold_sec)
            sec_num = extract_section_prefix(gold_sec) or sec_clean

            matches = parents_by_coord.get((ch_int, sec_num), [])
            if not matches:
                matches = parents_by_coord.get((ch_int, sec_clean.lower()), [])
        except (ValueError, TypeError):
            pass

    # Refine matches by printed_page if available
    if matches and gold_page is not None:
        page_matches = [
            p for p in matches
            if (p.get("min_page_no") or 0) <= gold_page <= (p.get("max_page_no") or 9999)
        ]
        if page_matches:
            matches = page_matches

    # 3. Fallback to chapter and printed_page across parents_corpus if no section match
    if not matches and gold_ch is not None and gold_page is not None and parents_corpus:
        try:
            ch_int = int(gold_ch)
            matches = [
                p for p in parents_corpus
                if (p.get("chapter_no") == ch_int or p.get("chapter") == ch_int)
                and (p.get("min_page_no") or 0) <= gold_page <= (p.get("max_page_no") or 9999)
            ]
        except (ValueError, TypeError):
            pass

    for p in matches:
        p_text = p.get("text", "").strip()
        if p_text and p_text not in contexts:
            contexts.append(p_text)

    if contexts:
        if return_metadata:
            return contexts, True, f"resolved_{len(contexts)}_parents"
        return contexts

    # Explicit fallback behavior: only when explicitly permitted
    if allow_fallback and fallback_text.strip():
        if return_metadata:
            return [fallback_text.strip()], False, "fallback_substituted"
        return [fallback_text.strip()]

    # Unresolved coordinate failure
    note = f"unresolved_coordinate:ch={gold_ch},sec={gold_sec},page={gold_page}"
    if return_metadata:
        return [], False, note
    return []


def verify_reference_context_coverage(
    benchmark_path: str = "",
    parents_path: str = "data/parents.json",
) -> Dict[str, Any]:
    """Audit all benchmark questions and report exact reference-context resolution statistics."""
    with open(benchmark_path, "r", encoding="utf-8") as f:
        benchmark = json.load(f)
    with open(parents_path, "r", encoding="utf-8") as f:
        parents = json.load(f)

    parents_by_coord: Dict[Tuple[int, str], List[Dict[str, Any]]] = {}
    parents_by_id: Dict[str, Dict[str, Any]] = {}
    for p in parents:
        pid = p.get("parent_id")
        if pid:
            parents_by_id[pid] = p
        ch = p.get("chapter_no") if p.get("chapter_no") is not None else p.get("chapter")
        sec_title = p.get("section_title") or p.get("section")
        if ch is not None and sec_title:
            try:
                ch_int = int(ch)
                sec_prefix = extract_section_prefix(str(sec_title))
                if sec_prefix:
                    parents_by_coord.setdefault((ch_int, sec_prefix), []).append(p)
                clean_sec = clean_section_title(str(sec_title)).lower()
                parents_by_coord.setdefault((ch_int, clean_sec), []).append(p)
            except (ValueError, TypeError):
                pass

    resolved_count = 0
    unresolved_qids = []

    for item in benchmark:
        qid = item.get("question_id", "UNKNOWN")
        gold = item.get("gold_evidence") or {}
        contexts, is_res, _ = resolve_reference_contexts(
            gold=gold,
            parents_by_coord=parents_by_coord,
            parents_by_id=parents_by_id,
            parents_corpus=parents,
            allow_fallback=False,
            return_metadata=True,
        )
        if is_res and contexts:
            resolved_count += 1
        else:
            unresolved_qids.append(qid)

    return {
        "total_questions": len(benchmark),
        "resolved_count": resolved_count,
        "unresolved_count": len(unresolved_qids),
        "resolution_rate": round(resolved_count / len(benchmark), 4) if benchmark else 0.0,
        "unresolved_qids": unresolved_qids,
    }


def prepare_ragas_records(
    benchmark_path: str = "",
    parents_path: str = "data/parents.json",
    pipeline: Optional[RAGPipeline] = None,
    max_samples: Optional[int] = None,
    save_path: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """
    Construct standardized RAGAS evaluation records from benchmark and pipeline.

    Each record contains:
      - question_id: str
      - user_input: str (question)
      - response: str (generated answer)
      - retrieved_contexts: List[str] (texts of retrieved sources)
      - reference: str (ground-truth expected answer)
      - reference_contexts: List[str] (ground-truth corpus passages)
      - reference_contexts_resolved: bool
      - reference_contexts_note: str
      - latency_ms: Dict with retrieval, generation, total
      - status: str ("success", "abstained", "error")
    """
    if not os.path.exists(benchmark_path):
        raise FileNotFoundError(f"Benchmark file not found: {benchmark_path}")
    if not os.path.exists(parents_path):
        raise FileNotFoundError(f"Parents corpus file not found: {parents_path}")

    with open(benchmark_path, "r", encoding="utf-8") as f:
        benchmark = json.load(f)

    with open(parents_path, "r", encoding="utf-8") as f:
        parents = json.load(f)

    # Index parents for fast, read-only coordinate resolution
    parents_by_coord: Dict[Tuple[int, str], List[Dict[str, Any]]] = {}
    parents_by_id: Dict[str, Dict[str, Any]] = {}
    for p in parents:
        pid = p.get("parent_id")
        if pid:
            parents_by_id[pid] = p
        ch = p.get("chapter_no") if p.get("chapter_no") is not None else p.get("chapter")
        sec_title = p.get("section_title") or p.get("section")
        if ch is not None and sec_title:
            try:
                ch_int = int(ch)
                sec_prefix = extract_section_prefix(str(sec_title))
                if sec_prefix:
                    parents_by_coord.setdefault((ch_int, sec_prefix), []).append(p)
                clean_sec = clean_section_title(str(sec_title)).lower()
                parents_by_coord.setdefault((ch_int, clean_sec), []).append(p)
            except (ValueError, TypeError):
                pass

    if max_samples:
        benchmark = benchmark[:max_samples]

    records: List[Dict[str, Any]] = []

    for idx, item in enumerate(benchmark, start=1):
        qid = item.get("question_id", f"Q{idx:03d}")
        q_text = item.get("question", "")
        ref_text = item.get("expected_answer", "")
        gold = item.get("gold_evidence") or {}

        ref_contexts, is_res, res_note = resolve_reference_contexts(
            gold=gold,
            parents_by_coord=parents_by_coord,
            parents_by_id=parents_by_id,
            parents_corpus=parents,
            allow_fallback=False,
            fallback_text=ref_text,
            return_metadata=True,
        )

        resp_text = ""
        ret_contexts: List[str] = []
        latency = {"retrieval_ms": 0.0, "generation_ms": 0.0, "total_ms": 0.0}
        status = "pending"

        if pipeline is not None:
            try:
                res = pipeline.query(q_text)
                resp_text = res.get("answer", "")
                sources = res.get("sources", [])
                ret_contexts = [
                    s.get("text", "").strip()
                    for s in sources
                    if isinstance(s, dict) and s.get("text")
                ]
                if not ret_contexts and res.get("context"):
                    ret_contexts = [res["context"].strip()]
                if not ret_contexts:
                    ret_contexts = [""]

                latency = {
                    "retrieval_ms": round(res.get("retrieval_latency_ms", 0.0), 2),
                    "generation_ms": round(res.get("generation_latency_ms", 0.0), 2),
                    "total_ms": round(res.get("total_latency_ms", 0.0), 2),
                }
                status = res.get("status", "success")
            except Exception as e:
                logger.error(f"Error executing pipeline query for {qid}: {e}")
                resp_text = f"Error during generation: {e}"
                ret_contexts = [""]
                status = "error"

        record = {
            "question_id": qid,
            "user_input": q_text,
            "response": resp_text,
            "retrieved_contexts": ret_contexts,
            "reference": ref_text,
            "reference_contexts": ref_contexts,
            "reference_contexts_resolved": is_res,
            "reference_contexts_note": res_note,
            "latency": latency,
            "status": status,
        }
        records.append(record)

    if save_path:
        parent_dir = os.path.dirname(save_path)
        if parent_dir:
            os.makedirs(parent_dir, exist_ok=True)
        with open(save_path, "w", encoding="utf-8") as f:
            json.dump(records, f, indent=2, ensure_ascii=False)
        logger.info(f"Saved {len(records)} RAGAS dataset records to {save_path}")

    return records


def records_to_hf_dataset(
    records: List[Dict[str, Any]],
    include_reference_contexts: bool = True,
) -> Dataset:
    """Convert list of RAGAS records to a HuggingFace Dataset object."""
    data: Dict[str, Any] = {
        "user_input": [r["user_input"] for r in records],
        "response": [r["response"] for r in records],
        "retrieved_contexts": [r["retrieved_contexts"] for r in records],
        "reference": [r["reference"] for r in records],
    }
    if include_reference_contexts:
        data["reference_contexts"] = [r.get("reference_contexts", []) for r in records]
    return Dataset.from_dict(data)


def _ragas_metrics_list() -> List[Any]:
    return [
        faithfulness,
        answer_relevancy,
        context_precision,
        context_recall,
        answer_correctness,
    ]


def _default_run_config(
    timeout: int = 240,
    max_retries: int = 2,
    max_wait: int = 30,
    max_workers: int = 1,
) -> RunConfig:
    return RunConfig(
        timeout=timeout,
        max_retries=max_retries,
        max_wait=max_wait,
        max_workers=max_workers,
    )


def _extract_ragas_result_row(
    rec: Dict[str, Any],
    row_dict: Dict[str, Any],
    idx: int,
) -> Dict[str, Any]:
    """Normalize one RAGAS pandas row into rounded floats or None."""
    scores = {m: _safe_metric_float(row_dict.get(m)) for m in RAGAS_METRIC_NAMES}
    has_failure = any(scores[m] is None for m in RAGAS_METRIC_NAMES)
    qid = rec.get("id") or rec.get("question_id") or f"Q{idx + 1:03d}"
    out: Dict[str, Any] = {
        "id": str(qid),
        "question_id": str(rec.get("question_id") or qid),
        "src": rec.get("src", "default"),
        "type": rec.get("type", ""),
        "user_input": row_dict.get("user_input", rec.get("user_input", "")),
        "response": row_dict.get("response", rec.get("response", "")),
        **scores,
        "status": "partial_or_failed" if has_failure else "success",
        "latency": rec.get("latency", {}),
    }
    return out


def _append_jsonl(path: Path, row: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    rows: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            raw = line.strip()
            if raw:
                rows.append(json.loads(raw))
    return rows


def _eval_ragas_batches(
    items: List[Dict[str, Any]],
    eval_llm: Any,
    eval_emb: Any,
    run_config: RunConfig,
    batch_size: int = 3,
    progress_path: Optional[Path] = None,
) -> Tuple[List[Dict[str, Any]], Dict[Tuple[str, str], str]]:
    """Run RAGAS evaluate() in small batches with per-item fallback and optional JSONL checkpointing."""
    metrics_list = _ragas_metrics_list()
    evaluated_rows: List[Dict[str, Any]] = []
    failed_errors: Dict[Tuple[str, str], str] = {}

    def _run_chunk(chunk: List[Dict[str, Any]]) -> None:
        ds = records_to_hf_dataset(chunk, include_reference_contexts=False)
        res = evaluate(
            dataset=ds,
            metrics=metrics_list,
            llm=eval_llm,
            embeddings=eval_emb,
            run_config=run_config,
        )
        df = res.to_pandas()
        if len(df) != len(chunk):
            raise RuntimeError(
                f"RAGAS returned {len(df)} rows for batch of size {len(chunk)}"
            )
        for pos, (_, row) in enumerate(df.iterrows()):
            parsed = _extract_ragas_result_row(chunk[pos], row.to_dict(), pos)
            evaluated_rows.append(parsed)
            if progress_path is not None:
                _append_jsonl(progress_path, parsed)

    step = max(1, batch_size)
    for start in range(0, len(items), step):
        chunk = items[start : start + step]
        try:
            _run_chunk(chunk)
        except Exception as batch_exc:
            if len(chunk) <= 1:
                rec = chunk[0]
                key = (str(rec.get("src", "default")), str(rec.get("id") or rec.get("question_id") or start))
                logger.error("RAGAS evaluation failed for %s: %s", key, batch_exc)
                failed_errors[key] = f"{type(batch_exc).__name__}: {batch_exc}"
                continue
            logger.warning("RAGAS batch failed (%s); falling back per item", batch_exc)
            for single in chunk:
                try:
                    _run_chunk([single])
                except Exception as item_exc:
                    key = (
                        str(single.get("src", "default")),
                        str(single.get("id") or single.get("question_id") or start),
                    )
                    logger.error("RAGAS evaluation failed for %s: %s", key, item_exc)
                    failed_errors[key] = f"{type(item_exc).__name__}: {item_exc}"

    return evaluated_rows, failed_errors


def evaluate_ragas_dataset(
    records: List[Dict[str, Any]],
    llm: Optional[LangchainLLMWrapper] = None,
    embeddings: Optional[LangchainEmbeddingsWrapper] = None,
    run_config: Optional[RunConfig] = None,
    output_dir: str = "evaluation/results/ragas",
    batch_size: int = 3,
    seed: int = 42,
    generator_model: str = DEFAULT_GENERATOR_MODEL,
    ollama_host: str = DEFAULT_OLLAMA_HOST,
    unload_models: Optional[bool] = None,
) -> Dict[str, Any]:
    """
    Execute RAGAS evaluation across all 5 metrics and save results.
    """
    os.makedirs(output_dir, exist_ok=True)
    eval_llm = llm or build_evaluator_llm(seed=seed, host=ollama_host)
    eval_emb = embeddings or build_evaluator_embeddings()
    cfg = run_config or _default_run_config()
    model_llm = _extract_llm_model_name(eval_llm)
    model_embeddings = _extract_embedding_model_name(eval_emb)
    do_unload = (llm is None) if unload_models is None else unload_models

    cleaned_records = []
    for idx, rec in enumerate(records):
        item = dict(rec)
        item["id"] = str(item.get("id") or item.get("question_id") or f"Q{idx + 1:03d}")
        item["question_id"] = str(item.get("question_id") or item["id"])
        item["src"] = str(item.get("src") or "default")
        item["response"] = clean_response_text(item.get("response", ""))
        cleaned_records.append(item)

    t0 = time.perf_counter()
    if do_unload and cleaned_records:
        unload_ollama_model(generator_model, host=ollama_host)

    evaluated_rows: List[Dict[str, Any]] = []
    failed_errors: Dict[Tuple[str, str], str] = {}
    try:
        if cleaned_records:
            evaluated_rows, failed_errors = _eval_ragas_batches(
                cleaned_records,
                eval_llm=eval_llm,
                eval_emb=eval_emb,
                run_config=cfg,
                batch_size=batch_size,
                progress_path=None,
            )
    finally:
        if do_unload and cleaned_records:
            unload_ollama_model(model_llm, host=ollama_host)
    duration_s = round(time.perf_counter() - t0, 2)

    by_key = {(r["src"], r["question_id"]): r for r in evaluated_rows}
    per_question_results: List[Dict[str, Any]] = []
    failed_evaluations = 0

    for idx, rec in enumerate(cleaned_records):
        key = (rec["src"], rec["question_id"])
        row = by_key.get(key)
        if row is None:
            failed_evaluations += 1
            per_question_results.append({
                "question_id": rec["question_id"],
                "user_input": rec.get("user_input", ""),
                "response": rec.get("response", ""),
                **{m: None for m in RAGAS_METRIC_NAMES},
                "error": failed_errors.get(key, "evaluation_failed"),
                "latency": rec.get("latency", {}),
            })
            continue

        if any(row.get(m) is None for m in RAGAS_METRIC_NAMES):
            failed_evaluations += 1
        per_question_results.append({
            "question_id": row["question_id"],
            "user_input": row["user_input"],
            "response": row["response"],
            **{m: row.get(m) for m in RAGAS_METRIC_NAMES},
            "latency": rec.get("latency", {}),
        })

    def _mean(key: str) -> Optional[float]:
        vals = [q[key] for q in per_question_results if q.get(key) is not None]
        return round(sum(vals) / len(vals), 4) if vals else None

    metrics_bootstrap = {
        m: bootstrap_ci(
            [q[m] for q in per_question_results if q.get(m) is not None],
            n_resamples=2000,
            seed=seed,
        )
        for m in RAGAS_METRIC_NAMES
    }

    summary = {
        "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "ragas_version": ragas.__version__,
        "model_llm": model_llm,
        "model_embeddings": model_embeddings,
        "total_questions": len(cleaned_records),
        "evaluated_successfully": len(cleaned_records) - failed_evaluations,
        "failed_evaluation_count": failed_evaluations,
        "total_evaluation_time_seconds": duration_s,
        "metrics_summary": {m: _mean(m) for m in RAGAS_METRIC_NAMES},
        "metrics_bootstrap": metrics_bootstrap,
        "per_question": per_question_results,
    }

    timestamp_str = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    summary_path = os.path.join(output_dir, f"ragas_evaluation_results_{timestamp_str}.json")
    latest_path = os.path.join(output_dir, "ragas_evaluation_results_latest.json")

    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    with open(latest_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    logger.info(f"Saved RAGAS evaluation results to {summary_path} and {latest_path}")
    return summary


def _allocate_per_source_budgets(
    counts_by_source: Dict[str, int],
    total_n: int,
) -> Dict[str, int]:
    """Allocate up to total_n samples across sources via balanced water-filling."""
    if not counts_by_source or total_n <= 0:
        return {s: 0 for s in counts_by_source}

    total_avail = sum(counts_by_source.values())
    if total_avail <= total_n:
        return dict(counts_by_source)

    alloc = {s: 0 for s in counts_by_source}
    remaining = total_n
    active = sorted(counts_by_source.keys())

    while remaining > 0 and active:
        share = max(1, remaining // len(active))
        next_active: List[str] = []
        progressed = False
        for s in active:
            if remaining <= 0:
                break
            cap = counts_by_source[s] - alloc[s]
            give = min(cap, share, remaining)
            if give > 0:
                alloc[s] += give
                remaining -= give
                progressed = True
            if alloc[s] < counts_by_source[s]:
                next_active.append(s)
        if not progressed:
            break
        active = next_active

    return alloc


def _stratified_sample_by_type(
    rows: List[Dict[str, Any]],
    k: int,
    seed: int,
) -> List[Dict[str, Any]]:
    """Deterministically sample k items stratified by question `type` using largest-remainder quotas."""
    if k <= 0 or not rows:
        return []
    if k >= len(rows):
        return sorted(rows, key=lambda r: (str(r.get("type", "")), str(r["id"])))

    rng = random.Random(seed)
    strata: Dict[str, List[Dict[str, Any]]] = {}
    for row in sorted(rows, key=lambda r: (str(r.get("type", "")), str(r["id"]))):
        q_type = str(row.get("type") or "text")
        strata.setdefault(q_type, []).append(row)

    for q_type in sorted(strata):
        rng.shuffle(strata[q_type])

    total = len(rows)
    quotas: Dict[str, int] = {}
    remainders: List[Tuple[float, str]] = []
    assigned = 0
    for q_type, items in strata.items():
        exact = (k * len(items)) / float(total)
        base = int(math.floor(exact))
        quotas[q_type] = base
        assigned += base
        remainders.append((exact - base, q_type))

    remainders.sort(key=lambda x: (-x[0], x[1]))
    for _, q_type in remainders:
        if assigned >= k:
            break
        if quotas[q_type] < len(strata[q_type]):
            quotas[q_type] += 1
            assigned += 1

    picked: List[Dict[str, Any]] = []
    for q_type in sorted(strata):
        picked.extend(strata[q_type][: quotas[q_type]])
    return picked


def _load_eligible_eval_dir_items(
    eval_dir: Union[str, Path],
    sets: Optional[Sequence[str]] = None,
    exclude_deictic: bool = True,
) -> List[Dict[str, Any]]:
    """Join answers.jsonl and testset.jsonl from eval_dir for answerable status=='success' items."""
    edir = Path(eval_dir)
    testset_path = edir / "testset.jsonl"
    answers_path = edir / "answers.jsonl"
    if not testset_path.exists():
        raise FileNotFoundError(f"Missing testset.jsonl in {eval_dir}")
    if not answers_path.exists():
        raise FileNotFoundError(f"Missing answers.jsonl in {eval_dir}")

    test_rows = _read_jsonl(testset_path)
    ans_rows = _read_jsonl(answers_path)

    test_by_key: Dict[Tuple[str, str], Dict[str, Any]] = {}
    test_by_id: Dict[str, Dict[str, Any]] = {}
    for r in test_rows:
        qid = str(r.get("id") or r.get("question_id") or "").strip()
        if not qid:
            continue
        src = str(r.get("src") or "default")
        test_by_key[(src, qid)] = r
        test_by_id.setdefault(qid, r)

    wanted_sets = set(sets) if sets else None
    eligible: List[Dict[str, Any]] = []
    seen_keys = set()

    for a in ans_rows:
        qid = str(a.get("id") or a.get("question_id") or "").strip()
        if not qid:
            continue
        src = str(a.get("src") or test_by_id.get(qid, {}).get("src") or "default")
        if wanted_sets is not None and src not in wanted_sets:
            continue
        key = (src, qid)
        if key in seen_keys:
            continue

        t = test_by_key.get(key) or test_by_id.get(qid)
        if not t:
            continue

        is_ans = bool(t.get("answerable", t.get("type") != "unanswerable")) and bool(
            a.get("answerable", True)
        )
        if not is_ans:
            continue
        if a.get("status") != "success":
            continue
        if exclude_deictic and src == "dev" and qid in DEICTIC_DEV_IDS:
            continue

        raw_ctxs = a.get("contexts") if "contexts" in a else a.get("retrieved_contexts")
        ctxs = [c.strip() for c in (raw_ctxs or []) if isinstance(c, str) and c.strip()]
        if not ctxs:
            continue

        ref = str(t.get("ref") or t.get("reference") or t.get("expected_answer") or "").strip()
        if not ref:
            continue

        cleaned_resp = clean_response_text(str(a.get("answer") or a.get("response") or ""))
        if not cleaned_resp:
            continue

        q_text = str(t.get("q") or t.get("question") or "").strip()
        if not q_text:
            continue

        seen_keys.add(key)
        eligible.append({
            "id": qid,
            "question_id": qid,
            "src": src,
            "type": str(t.get("type") or "text"),
            "user_input": q_text,
            "response": cleaned_resp,
            "retrieved_contexts": ctxs,
            "reference": ref,
            "latency": a.get("latency", {}),
        })

    return eligible


def select_fast_ragas_items(
    eval_dir: Union[str, Path],
    n: int = 30,
    seed: int = 42,
    sets: Optional[Sequence[str]] = None,
    exclude_deictic: bool = True,
) -> Dict[str, Any]:
    """Select up to n stratified answerable status=='success' items per source from eval_dir."""
    if n < 1:
        raise ValueError(f"n must be >= 1, got {n}")

    eligible = _load_eligible_eval_dir_items(
        eval_dir, sets=sets, exclude_deictic=exclude_deictic
    )
    by_src: Dict[str, List[Dict[str, Any]]] = {}
    for item in eligible:
        by_src.setdefault(item["src"], []).append(item)

    counts = {s: len(by_src[s]) for s in sorted(by_src)}
    alloc = _allocate_per_source_budgets(counts, n)

    selected: List[Dict[str, Any]] = []
    by_source_ids: Dict[str, List[str]] = {}
    for idx, src in enumerate(sorted(by_src)):
        picked = _stratified_sample_by_type(by_src[src], alloc[src], seed=seed + idx)
        selected.extend(picked)
        by_source_ids[src] = [r["id"] for r in picked]

    return {
        "n_requested": n,
        "n_selected": len(selected),
        "seed": seed,
        "exclude_deictic_dev": exclude_deictic,
        "per_source_counts": {s: len(by_source_ids[s]) for s in sorted(by_source_ids)},
        "by_source": by_source_ids,
        "ids": [r["id"] for r in selected],
        "items": selected,
    }


def _load_or_select_fast_items(
    eval_dir: Path,
    out_path: Path,
    n: int,
    seed: int,
    sets: Optional[Sequence[str]],
    force: bool,
) -> Dict[str, Any]:
    """Load persisted ragas_fast30_ids.json when compatible, else select and persist."""
    ids_path = out_path / "ragas_fast30_ids.json"
    eligible = _load_eligible_eval_dir_items(eval_dir, sets=sets, exclude_deictic=True)
    eligible_map = {(r["src"], r["id"]): r for r in eligible}

    if ids_path.exists() and not force:
        try:
            saved = json.loads(ids_path.read_text(encoding="utf-8"))
            saved_pairs = [
                (str(entry["src"]), str(entry["id"]))
                for entry in saved.get("selected_records", [])
                if isinstance(entry, dict) and entry.get("src") and entry.get("id")
            ]
            if (
                saved.get("n_requested") == n
                and saved.get("seed") == seed
                and saved_pairs
                and all(pair in eligible_map for pair in saved_pairs)
            ):
                items = [eligible_map[pair] for pair in saved_pairs]
                return {**saved, "items": items}
        except Exception:
            pass

    selection = select_fast_ragas_items(
        eval_dir, n=n, seed=seed, sets=sets, exclude_deictic=True
    )
    persisted = {
        "n_requested": selection["n_requested"],
        "n_selected": selection["n_selected"],
        "seed": selection["seed"],
        "exclude_deictic_dev": selection["exclude_deictic_dev"],
        "per_source_counts": selection["per_source_counts"],
        "by_source": selection["by_source"],
        "ids": selection["ids"],
        "selected_records": [
            {"src": r["src"], "id": r["id"], "type": r["type"]}
            for r in selection["items"]
        ],
    }
    ids_path.write_text(json.dumps(persisted, indent=2, ensure_ascii=False), encoding="utf-8")
    return {**persisted, "items": selection["items"]}


def _archive_progress_if_judge_changed(
    prog_path: Path,
    meta_path: Path,
    active_llm: str,
    force: bool,
) -> None:
    """Reset or archive existing ragas_progress.jsonl if force=True or judge model changed."""
    if force:
        if prog_path.exists():
            prog_path.unlink()
        return

    if not prog_path.exists():
        return

    prev_llm = None
    if meta_path.exists():
        try:
            prev_meta = json.loads(meta_path.read_text(encoding="utf-8"))
            prev_llm = prev_meta.get("model_llm")
        except Exception:
            prev_llm = None

    if prev_llm != active_llm:
        safe_tag = re.sub(r"[^a-zA-Z0-9._-]+", "_", str(prev_llm or "unknown"))
        archive_path = prog_path.parent / f"ragas_progress.{safe_tag}.bak.jsonl"
        if not archive_path.exists():
            shutil.copy2(prog_path, archive_path)
        prog_path.unlink()
        logger.info(
            "Archived stale RAGAS progress (judge=%s -> %s) to %s",
            prev_llm,
            active_llm,
            archive_path,
        )


def _summarize_ragas_subset(
    rows: List[Dict[str, Any]],
    seed: int,
    bootstrap_resamples: int,
) -> Dict[str, Any]:
    """Compute per-source RAGAS bootstrap CIs and failure counts."""
    eval_ok = sum(
        1 for r in rows if all(r.get(m) is not None for m in RAGAS_METRIC_NAMES)
    )
    return {
        "n": len(rows),
        "evaluated_successfully": eval_ok,
        "failed_evaluation_count": len(rows) - eval_ok,
        "metrics_summary": {
            m: bootstrap_ci(
                [r.get(m) for r in rows],
                n_resamples=bootstrap_resamples,
                seed=seed,
            )
            for m in RAGAS_METRIC_NAMES
        },
    }


def run_fast_ragas_eval(
    eval_dir: Union[str, Path],
    n: int = 30,
    seed: int = 42,
    out_dir: Optional[Union[str, Path]] = None,
    llm: Optional[LangchainLLMWrapper] = None,
    embeddings: Optional[LangchainEmbeddingsWrapper] = None,
    judge_model: str = DEFAULT_RAGAS_LLM,
    emb_model: str = DEFAULT_RAGAS_EMBEDDINGS,
    host: str = DEFAULT_OLLAMA_HOST,
    batch_size: int = 3,
    timeout: int = 240,
    max_retries: int = 2,
    max_wait: int = 30,
    max_workers: int = 1,
    sets: Optional[Sequence[str]] = None,
    force: bool = False,
    bootstrap_resamples: int = 2000,
    generator_model: str = DEFAULT_GENERATOR_MODEL,
) -> Dict[str, Any]:
    """
    Execute clean Fast-30 RAGAS evaluation on existing eval-dir outputs without re-running RAG.

    Selects up to `n` stratified answerable `status=="success"` items per source, persists
    `ragas_fast30_ids.json`, cleans responses via `clean_response_text()`, drops unused
    `reference_contexts`, checkpoints progress to `ragas_progress.jsonl` + `ragas_meta.json`,
    unloads `gemma3:4b` before and the judge model in `finally:`, and reports per-source
    2000-resample 95% bootstrap CIs and `failed_evaluation_count`.
    """
    edir = Path(eval_dir)
    out_path = Path(out_dir) if out_dir is not None else edir
    out_path.mkdir(parents=True, exist_ok=True)

    selection = _load_or_select_fast_items(
        eval_dir=edir,
        out_path=out_path,
        n=n,
        seed=seed,
        sets=sets,
        force=force,
    )
    selected_items = selection["items"]

    active_llm_name = _extract_llm_model_name(llm, fallback=judge_model) if llm is not None else judge_model
    active_emb_name = _extract_embedding_model_name(embeddings, fallback=emb_model) if embeddings is not None else emb_model

    prog_path = out_path / "ragas_progress.jsonl"
    meta_path = out_path / "ragas_meta.json"
    _archive_progress_if_judge_changed(prog_path, meta_path, active_llm_name, force=force)

    meta_payload = {
        "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "ragas_version": ragas.__version__,
        "model_llm": active_llm_name,
        "model_embeddings": active_emb_name,
        "temperature": 0.0,
        "seed": seed,
        "num_ctx": 8192,
        "format": "json",
        "normalize_embeddings": True,
        "batch_size": batch_size,
        "run_config": {
            "timeout": timeout,
            "max_retries": max_retries,
            "max_wait": max_wait,
            "max_workers": max_workers,
        },
        "eval_dir": str(edir),
        "n_requested": n,
        "n_selected": len(selected_items),
    }
    meta_path.write_text(json.dumps(meta_payload, indent=2, ensure_ascii=False), encoding="utf-8")

    completed_by_key: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for row in _read_jsonl(prog_path):
        qid = str(row.get("id") or row.get("question_id") or "")
        src = str(row.get("src") or "default")
        if qid and any(_safe_metric_float(row.get(m)) is not None for m in RAGAS_METRIC_NAMES):
            completed_by_key[(src, qid)] = row

    todo = [
        item
        for item in selected_items
        if (item["src"], item["id"]) not in completed_by_key
    ]

    t0 = time.perf_counter()
    failed_errors: Dict[Tuple[str, str], str] = {}
    if todo:
        eval_llm = llm or build_evaluator_llm(
            model=judge_model,
            host=host,
            temperature=0.0,
            seed=seed,
            num_ctx=8192,
            format="json",
        )
        eval_emb = embeddings or build_evaluator_embeddings(
            model_name=emb_model,
            normalize_embeddings=True,
        )
        active_llm_name = _extract_llm_model_name(eval_llm, fallback=active_llm_name)
        active_emb_name = _extract_embedding_model_name(eval_emb, fallback=active_emb_name)
        meta_payload["model_llm"] = active_llm_name
        meta_payload["model_embeddings"] = active_emb_name
        meta_path.write_text(json.dumps(meta_payload, indent=2, ensure_ascii=False), encoding="utf-8")

        cfg = _default_run_config(
            timeout=timeout,
            max_retries=max_retries,
            max_wait=max_wait,
            max_workers=max_workers,
        )
        unload_ollama_model(generator_model, host=host)
        try:
            new_rows, failed_errors = _eval_ragas_batches(
                todo,
                eval_llm=eval_llm,
                eval_emb=eval_emb,
                run_config=cfg,
                batch_size=batch_size,
                progress_path=prog_path,
            )
            for row in new_rows:
                completed_by_key[(row["src"], row["id"])] = row
        finally:
            unload_ollama_model(active_llm_name, host=host)

    duration_s = round(time.perf_counter() - t0, 2)

    per_question: List[Dict[str, Any]] = []
    for item in selected_items:
        key = (item["src"], item["id"])
        row = completed_by_key.get(key)
        if row is not None:
            per_question.append(row)
        else:
            per_question.append({
                "id": item["id"],
                "question_id": item["id"],
                "src": item["src"],
                "type": item["type"],
                "user_input": item["user_input"],
                "response": item["response"],
                **{m: None for m in RAGAS_METRIC_NAMES},
                "status": "failed",
                "error": failed_errors.get(key, "evaluation_failed"),
                "latency": item.get("latency", {}),
            })

    sources_present = sorted({item["src"] for item in selected_items})
    multi_source = len(sources_present) > 1
    per_source_summary = {
        src: _summarize_ragas_subset(
            [r for r in per_question if r["src"] == src],
            seed=seed,
            bootstrap_resamples=bootstrap_resamples,
        )
        for src in sources_present
    }

    evaluated_ok = sum(
        1 for r in per_question if all(r.get(m) is not None for m in RAGAS_METRIC_NAMES)
    )
    failed_count = len(per_question) - evaluated_ok

    summary: Dict[str, Any] = {
        "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "ragas_version": ragas.__version__,
        "model_llm": active_llm_name,
        "model_embeddings": active_emb_name,
        "reporting_mode": "per_source_only" if multi_source else "single_source",
        "pooled_combined_omitted": multi_source,
        "eval_dir": str(edir),
        "ids_file": str(out_path / "ragas_fast30_ids.json"),
        "progress_file": str(prog_path),
        "meta_file": str(meta_path),
        "n_requested": n,
        "total_questions": len(per_question),
        "evaluated_successfully": evaluated_ok,
        "failed_evaluation_count": failed_count,
        "total_evaluation_time_seconds": duration_s,
        "sources": per_source_summary,
        "per_question": per_question,
    }
    if len(sources_present) == 1:
        summary["metrics_summary"] = per_source_summary[sources_present[0]]["metrics_summary"]

    timestamp_str = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    summary_path = out_path / f"ragas_evaluation_results_{timestamp_str}.json"
    latest_path = out_path / "ragas_evaluation_results_latest.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    latest_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    logger.info("Saved Fast-30 RAGAS results to %s and %s", summary_path, latest_path)
    return summary


def main(argv: Optional[List[str]] = None) -> int:
    """CLI entrypoint for Fast-30 RAGAS evaluation on an existing evaluation directory."""
    parser = argparse.ArgumentParser(
        description="Run clean Fast-30 RAGAS evaluation on existing eval-dir outputs without re-running RAG."
    )
    parser.add_argument("--eval-dir", required=True, help="Directory containing answers.jsonl and testset.jsonl")
    parser.add_argument("--n", type=int, default=30, help="Target total stratified items (default: 30)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42)")
    parser.add_argument("--out", default=None, help="Output directory (defaults to --eval-dir)")
    parser.add_argument("--judge-model", default=DEFAULT_RAGAS_LLM, help="RAGAS judge model (default: llama3.1:latest)")
    parser.add_argument("--emb-model", default=DEFAULT_RAGAS_EMBEDDINGS, help="Embedding model (default: BAAI/bge-small-en-v1.5)")
    parser.add_argument("--host", default=DEFAULT_OLLAMA_HOST, help="Ollama host URL")
    parser.add_argument("--batch-size", type=int, default=3, help="RAGAS batch size (default: 3)")
    parser.add_argument("--timeout", type=int, default=240, help="RAGAS timeout seconds (default: 240)")
    parser.add_argument("--max-retries", type=int, default=2, help="RAGAS max retries (default: 2)")
    parser.add_argument("--max-wait", type=int, default=30, help="RAGAS max wait seconds (default: 30)")
    parser.add_argument("--max-workers", type=int, default=1, help="RAGAS max workers (default: 1)")
    parser.add_argument("--sets", nargs="+", default=None, help="Optional subset of source names to include")
    parser.add_argument("--force", action="store_true", help="Reset persisted IDs and progress checkpoint")
    args = parser.parse_args(argv)

    summary = run_fast_ragas_eval(
        eval_dir=args.eval_dir,
        n=args.n,
        seed=args.seed,
        out_dir=args.out,
        judge_model=args.judge_model,
        emb_model=args.emb_model,
        host=args.host,
        batch_size=args.batch_size,
        timeout=args.timeout,
        max_retries=args.max_retries,
        max_wait=args.max_wait,
        max_workers=args.max_workers,
        sets=args.sets,
        force=args.force,
    )
    print(
        f"Fast RAGAS done: total={summary['total_questions']} "
        f"ok={summary['evaluated_successfully']} failed={summary['failed_evaluation_count']} "
        f"judge={summary['model_llm']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
