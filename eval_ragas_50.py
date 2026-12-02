"""
eval_ragas_50.py — 50-Question Evaluation & Report Generator (`data/eval_v2/ragas_50`).

Upgrades over the pre-`v2-fixes` baseline:
  1. Uncapped top-k=10 parent retrieval adapter matching the HybridRetriever + MiniLM
     reranker (+ Stage-1 Gate verification).
  2. Meaningful IR metrics: Hit@1/3/4/10, Precision@1, Page-Recall@4/10, Parent-Recall@4/10,
     MRR@4/10, NDCG@4/10 (dropping distorted P@5/P@10 on ~1.3-gold-parent queries).
  3. Rigorous NLI faithfulness (`cross-encoder/nli-deberta-v3-small`, max_length=512): reads
     `id2label`, converts logits via softmax, marks entailed (`max P(entail) >= 0.5`),
     contradicted (`P(contra) >= 0.9` on highest-lexical-overlap window), else neutral,
     summing to 100% and exporting 25-sentence `nli_audit.csv` for blind verification.
  4. External RAGAS judge (`llama3.1:latest` by default) with citation/HTML cleanup so `[S1]`
     brackets don't trigger false `noncommittal=1` zeros, plus `--reuse-gemma-ragas` / `--skip-ragas`.
  5. Writes crisp numbers-only summary markdown + detailed `EVAL_REPORT.md` in `--work-dir`.
"""

from __future__ import annotations

import argparse
import datetime
import gc
import hashlib
import json
import logging
import math
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.request
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

os.environ.setdefault("RAGAS_DO_NOT_TRACK", "true")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("eval_ragas_50")

for _noisy in ("httpx", "httpcore", "urllib3", "sentence_transformers", "chromadb"):
    logging.getLogger(_noisy).setLevel(logging.WARNING)

KS = [1, 3, 4, 5, 10]
PROD_K = 5
NLI_MODEL = "cross-encoder/nli-deberta-v3-small"
JUDGE_MODEL = "llama3.1:latest"
SEED = 42

DEFAULT_TESTSET = "evaluation/testdata/regression_50.jsonl"
DEFAULT_SEED_RECORDS = "evaluation/results/regression_eval/stage1_outputs.jsonl"
DEFAULT_FALLBACK_RECORDS = ""
DEFAULT_SEED_JUDGMENTS = "evaluation/results/regression_eval/stage2_judgments.jsonl"
DEFAULT_SEED_RAGAS = "evaluation/results/regression_eval/stage4_ragas_progress.jsonl"
DEFAULT_WORK_DIR = "evaluation/results/regression_eval"
DEFAULT_REPORT_PATH = "evaluation/results/regression_eval/report.md"

STAGE_ARTIFACTS = {
    "rag": ["stage1_outputs.jsonl", "gate1_retrieval_check.json"],
    "judge": ["stage2_judgments.jsonl"],
    "metrics": ["stage3_metrics.json", "stage3_claims.jsonl"],
    "ragas": ["stage4_ragas_progress.jsonl", "stage4_ragas_meta.json"],
    "report": ["summary.json", "EVAL_REPORT.md"],
}

_STOPWORDS = set(
    "a an the of and or to in on for with is are was were be by as at it its this that these those from which than then into can".split()
)


# ---------------------------------------------------------------------------
# I/O, Backup & Provenance Helpers
# ---------------------------------------------------------------------------

def read_jsonl(path: str | Path) -> List[Dict[str, Any]]:
    """Load non-empty JSON lines from path, or return [] if missing."""
    p = Path(path)
    if not p.exists():
        return []
    rows: List[Dict[str, Any]] = []
    with open(p, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def append_jsonl(path: str | Path, row: Dict[str, Any]) -> None:
    """Append one JSON object as a line, creating parent directories if needed."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _file_sha256(path: str | Path) -> str:
    """Return SHA-256 hex digest of a file, or 'missing' if absent."""
    p = Path(path)
    if not p.exists():
        return "missing"
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def load_questions(path: str = DEFAULT_TESTSET) -> List[Dict[str, Any]]:
    """Load and normalize the 50 RAGAS benchmark questions."""
    raw = read_jsonl(path)
    if not raw:
        raise FileNotFoundError(f"Missing or empty benchmark file: {path}")
    out: List[Dict[str, Any]] = []
    seen: Set[str] = set()
    for r in raw:
        item = dict(r)
        qid = str(item.get("id") or item.get("question_id") or "").strip()
        if not qid:
            raise ValueError(f"Question missing 'id' in {path}")
        if qid in seen:
            raise ValueError(f"Duplicate question ID in {path}: {qid}")
        seen.add(qid)
        item["id"] = qid
        item.setdefault("q", item.get("question", ""))
        item.setdefault("question", item.get("q", ""))
        if "ref" not in item:
            item["ref"] = item.get("reference_answer")
        if "reference_answer" not in item:
            item["reference_answer"] = item.get("ref")
        if "gold_pages" not in item:
            item["gold_pages"] = item.get("printed_page") or []
        if "answerable" not in item:
            item["answerable"] = item.get("type") != "unanswerable"
        out.append(item)
    return out


def unload_ollama_model(model: str, host: str = "http://localhost:11434") -> None:
    """Ask Ollama to unload a model cleanly to free RAM between stages."""
    try:
        url = host.rstrip("/") + "/api/generate"
        payload = json.dumps({"model": model, "keep_alive": 0}).encode("utf-8")
        req = urllib.request.Request(
            url, data=payload, headers={"Content-Type": "application/json"}, method="POST"
        )
        with urllib.request.urlopen(req, timeout=10) as resp:
            resp.read()
        logger.info("Unloaded Ollama model '%s'", model)
    except Exception as exc:
        logger.debug("Could not unload Ollama model '%s' (%s)", model, exc)


def clear_stage_artifacts(work_dir: str, stage: str) -> None:
    """Delete cached stage checkpoint file(s) before a forced re-run."""
    wd = Path(work_dir)
    targets = (
        [fname for files in STAGE_ARTIFACTS.values() for fname in files]
        if stage == "all"
        else STAGE_ARTIFACTS.get(stage, [])
    )
    for fname in targets:
        p = wd / fname
        if p.exists():
            p.unlink()
            logger.info("Removed cached stage artifact (--force): %s", p)


def _compact_parent_hit(hit: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "parent_id": hit.get("parent_id"),
        "chapter_no": hit.get("chapter_no"),
        "section_title": hit.get("section_title"),
        "min_page_no": hit.get("min_page_no", hit.get("page_start")),
        "max_page_no": hit.get("max_page_no", hit.get("page_end")),
    }


def _load_seed_records(
    seed_path: str = DEFAULT_SEED_RECORDS,
    fallback_path: str = DEFAULT_FALLBACK_RECORDS,
) -> Dict[str, Dict[str, Any]]:
    """Index valid saved Stage-1 outputs from JSONL (v1 stage1) or JSON (pipeline_records)."""
    if not seed_path:
        return {}
    valid: Dict[str, Dict[str, Any]] = {}
    for src_path in (fallback_path, seed_path):
        if not src_path:
            continue
        p = Path(src_path)
        if not p.exists():
            continue
        try:
            if p.suffix == ".jsonl":
                rows = read_jsonl(p)
            else:
                loaded = json.loads(p.read_text(encoding="utf-8"))
                rows = loaded if isinstance(loaded, list) else []
        except Exception as exc:
            logger.warning("Could not parse seed records %s (%s)", src_path, exc)
            continue

        for r in rows:
            qid = str(r.get("id") or r.get("question_id") or "").strip()
            status = r.get("status", "")
            ans = (r.get("answer") or r.get("response") or "").strip()
            raw_ctxs = r.get("contexts") if "contexts" in r else r.get("retrieved_contexts")
            ctxs = [c.strip() for c in (raw_ctxs or []) if isinstance(c, str) and c.strip()]
            lat = r.get("latency_ms")
            if lat is None:
                lat = (r.get("latency") or {}).get("total_ms", 0.0)
            is_valid = (status == "success" and bool(ans) and bool(ctxs)) or (status == "abstained" and bool(ans))
            if qid and is_valid:
                valid[qid] = {
                    "answer": ans,
                    "contexts": ctxs,
                    "status": status,
                    "latency_ms": float(lat or 0.0),
                }
    return valid


# ---------------------------------------------------------------------------
# Uncapped Top-K Hybrid Retrieval Adapter (No src/ Modification)
# ---------------------------------------------------------------------------

def retrieve_uncapped_k(
    retriever: Any,
    query: str,
    k: int = 10,
    chapter_no: Optional[int] = None,
    page_no: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """Retrieve top-k ranked parent sections using frozen hybrid+rerank logic without word cap."""
    from src.rag.retrieval.dense import expand_to_parents

    hr = getattr(retriever, "_hybrid", None)
    if hr is None:
        raw = retriever.cfg.raw if hasattr(retriever.cfg, "raw") else retriever.cfg
        pool_size = raw.get("CANDIDATE_POOL_SIZE", 40)
        filters: Dict[str, Any] = {}
        if chapter_no is not None:
            filters["chapter_no"] = chapter_no
        if page_no is not None:
            filters["min_page_no"] = {"$lte": page_no}
        cands = retriever.retrieve_candidates(query, n=pool_size, filters=filters or None, mode="dense")
        return expand_to_parents(cands, retriever.parents, max_parents=k, max_words=1_000_000)

    raw = hr.cfg.raw if hasattr(hr.cfg, "raw") else hr.cfg
    pool_size = raw.get("CANDIDATE_POOL_SIZE", 40)
    filters = {}
    if chapter_no is not None:
        filters["chapter_no"] = chapter_no
    if page_no is not None:
        filters["min_page_no"] = {"$lte": page_no}

    dense_cands = hr._dense_candidates(query, n=pool_size, filters=filters or None)
    bm25_cands = hr._bm25_candidates(query, n=pool_size, chapter_no=chapter_no, page_no=page_no)
    label_cands = hr._label_matches(query, chapter_no=chapter_no, page_no=page_no)
    narr_fn = getattr(hr, "_narrative_label_matches", None)
    narr_cands = narr_fn(query, chapter_no=chapter_no, page_no=page_no) if callable(narr_fn) else []
    if isinstance(narr_cands, list) and narr_cands:
        fused = hr._rrf_fuse(dense_cands, bm25_cands, label_cands, narrative_cands=narr_cands)
    else:
        fused = hr._rrf_fuse(dense_cands, bm25_cands, label_cands)

    top_child_type = fused[0].get("chunk_type", "text") if fused else "text"
    allowed_types = ("text", "formula", "table") if hr.reranker_include_tables else ("text", "formula")
    has_table_top = hr.reranker_include_tables and any(c.get("chunk_type") == "table" for c in fused[:5])
    should_rerank = (
        hr.reranker is not None
        and hr.reranker_weight > 0
        and not label_cands
        and (top_child_type in allowed_types or has_table_top)
    )

    if should_rerank:
        wide_parents = expand_to_parents(
            fused,
            hr.parents,
            max_parents=max(k, hr.rerank_top_parents),
            max_words=1_000_000,
        )
        if len(wide_parents) > 1:
            return hr._rerank_parents(query, wide_parents, k, max_words=1_000_000)

    return expand_to_parents(fused, hr.parents, max_parents=k, max_words=1_000_000)


# ---------------------------------------------------------------------------
# Stage 1: RAG Inference (reusing saved answers) + Uncapped k=10 Retrieval
# ---------------------------------------------------------------------------

def run_stage1_rag(
    questions: List[Dict[str, Any]],
    work_dir: str = DEFAULT_WORK_DIR,
    seed_records_path: str = DEFAULT_SEED_RECORDS,
    k: int = PROD_K,
    retrieval_k: int = 10,
    max_retries: int = 2,
    retry_delay_s: float = 2.0,
) -> str:
    """Collect RAG outputs (reusing valid Stage-1 records) and uncapped k=10 parent rankings."""
    from src.rag.config import load_config
    from src.rag.generation.generator import detect_scope
    from src.rag.pipeline import RAGPipeline

    out_path = os.path.join(work_dir, "stage1_outputs.jsonl")
    existing = read_jsonl(out_path)
    done_ids = {r["id"] for r in existing if r.get("status") != "llm_error"}

    if existing and len(done_ids) < len(existing):
        clean_existing = [r for r in existing if r["id"] in done_ids]
        with open(out_path, "w", encoding="utf-8") as f:
            for row in clean_existing:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

    todo = [q for q in questions if q["id"] not in done_ids]
    seed_by_id = _load_seed_records(seed_records_path)
    logger.info(
        "Stage 1 (RAG): total=%d, already_done=%d, todo=%d, reusable_seeds=%d",
        len(questions), len(done_ids), len(todo), sum(1 for q in todo if q["id"] in seed_by_id),
    )
    if not todo:
        return out_path

    cfg = load_config()
    pipeline = RAGPipeline(cfg, k=k)
    llm_called = False
    gate_rows: List[Dict[str, Any]] = []

    try:
        for idx, q in enumerate(todo, 1):
            qid = q["id"]
            q_text = q["q"]

            ch, pg = detect_scope(q_text)
            try:
                hits_k10 = retrieve_uncapped_k(pipeline.retriever, q_text, k=retrieval_k, chapter_no=ch, page_no=pg)
            except Exception as exc:
                logger.warning("[%s] uncapped retrieval@%d failed (%s)", qid, retrieval_k, exc)
                hits_k10 = []

            # Stage-1 Retrieval Gate verification on first 5 answerable questions
            if q.get("answerable", True) and len(gate_rows) < 5:
                try:
                    prod_k4 = pipeline.retriever.retrieve(q_text, k=k, chapter_no=ch, page_no=pg)
                    prod_ids = [h.get("parent_id") for h in prod_k4]
                    uncap_ids = [h.get("parent_id") for h in hits_k10]
                    prod_set = set(prod_ids)
                    prefix_match = (uncap_ids[: len(prod_ids)] == prod_ids)
                    order_preserved = ([pid for pid in uncap_ids if pid in prod_set] == prod_ids)
                    gate_rows.append(
                        {
                            "id": qid,
                            "prod_k4_ids": prod_ids,
                            "uncapped_k4_ids": uncap_ids[:k],
                            "len_k10": len(hits_k10),
                            "prefix_match": prefix_match,
                            "order_preserved": order_preserved,
                        }
                    )
                except Exception as exc:
                    gate_rows.append({"id": qid, "error": str(exc), "len_k10": len(hits_k10), "prefix_match": False, "order_preserved": False})

            seeded = seed_by_id.get(qid)
            if seeded is not None:
                row = {
                    "id": qid,
                    "q": q_text,
                    "answerable": bool(q.get("answerable", True)),
                    "answer": seeded["answer"],
                    "contexts": seeded["contexts"],
                    "status": seeded["status"],
                    "error": None,
                    "latency_ms": seeded["latency_ms"],
                    "retrieved_k10": [_compact_parent_hit(h) for h in hits_k10],
                    "seeded_from_stage1": True,
                }
                append_jsonl(out_path, row)
                logger.info(
                    "[%d/%d] %s — reused seed (%s) + uncapped_k10=%d",
                    idx, len(todo), qid, seeded["status"], len(hits_k10),
                )
                continue

            llm_called = True
            res: Dict[str, Any] = {}
            for attempt in range(1, max_retries + 2):
                try:
                    t0 = time.perf_counter()
                    res = pipeline.query(q_text, k=k)
                    if not res.get("total_latency_ms"):
                        res["total_latency_ms"] = (time.perf_counter() - t0) * 1000.0
                    if res.get("status") != "llm_error" or attempt > max_retries:
                        break
                    logger.warning("[%s] transient llm_error, retry %d/%d", qid, attempt, max_retries)
                    time.sleep(retry_delay_s * attempt)
                except Exception as exc:
                    if attempt > max_retries:
                        res = {"answer": "", "sources": [], "status": "llm_error", "error": str(exc), "total_latency_ms": 0.0}
                        break
                    logger.warning("[%s] query exception (%s), retry %d/%d", qid, exc, attempt, max_retries)
                    time.sleep(retry_delay_s * attempt)

            sources = res.get("sources") or []
            contexts = [s["text"].strip() for s in sources if isinstance(s, dict) and s.get("text")]
            if not contexts and res.get("context"):
                contexts = [str(res["context"]).strip()]

            row = {
                "id": qid,
                "q": q_text,
                "answerable": bool(q.get("answerable", True)),
                "answer": (res.get("answer") or "").strip(),
                "contexts": contexts,
                "status": res.get("status", "success"),
                "error": res.get("error"),
                "latency_ms": round(float(res.get("total_latency_ms", 0.0)), 2),
                "retrieved_k10": [_compact_parent_hit(h) for h in hits_k10],
                "verification": res.get("verification"),
                "seeded_from_stage1": False,
            }
            append_jsonl(out_path, row)
            logger.info("[%d/%d] %s — %s (%.0f ms)", idx, len(todo), qid, row["status"], row["latency_ms"])

        if gate_rows:
            gt_4 = sum(1 for g in gate_rows if g.get("len_k10", 0) > 4)
            matches = sum(1 for g in gate_rows if g.get("prefix_match") or g.get("order_preserved"))
            gate_summary = {
                "checked": len(gate_rows),
                "len_gt_4_count": gt_4,
                "prefix_match_count": matches,
                "passed": (gt_4 >= min(3, len(gate_rows)) and matches == len(gate_rows)),
                "rows": gate_rows,
            }
            os.makedirs(work_dir, exist_ok=True)
            Path(os.path.join(work_dir, "gate1_retrieval_check.json")).write_text(
                json.dumps(gate_summary, indent=2), encoding="utf-8"
            )
            logger.info(
                "Gate 1 Retrieval Check: len>4=%d/%d, prefix_match=%d/%d",
                gt_4, len(gate_rows), matches, len(gate_rows),
            )
    finally:
        if llm_called:
            raw_cfg = cfg.raw if hasattr(cfg, "raw") else cfg
            unload_ollama_model(raw_cfg.get("LLM_MODEL", "gemma3:4b"), host=raw_cfg.get("OLLAMA_HOST", "http://localhost:11434"))
        del pipeline
        gc.collect()

    return out_path


# ---------------------------------------------------------------------------
# Stage 2: Reference-Based Answer Correctness Judge (llama3.1:latest)
# ---------------------------------------------------------------------------

def run_stage2_judge(
    questions: List[Dict[str, Any]],
    work_dir: str = DEFAULT_WORK_DIR,
    judge_model: str = JUDGE_MODEL,
    seed_judgments_path: str = DEFAULT_SEED_JUDGMENTS,
) -> str:
    """Run local LLM judge (0/1/2 normalized to [0, 1]), reusing prior valid judgments."""
    import ollama
    from eval_rag import JUDGE_PROMPT
    from src.rag.config import load_config

    cfg = load_config()
    raw_cfg = cfg.raw if hasattr(cfg, "raw") else cfg
    ollama_host = raw_cfg.get("OLLAMA_HOST", "http://localhost:11434")

    s1_by_id = {r["id"]: r for r in read_jsonl(os.path.join(work_dir, "stage1_outputs.jsonl"))}
    out_path = os.path.join(work_dir, "stage2_judgments.jsonl")
    done_rows = read_jsonl(out_path)
    done_ids = {r["id"] for r in done_rows}

    seed_by_id = {r["id"]: r for r in read_jsonl(seed_judgments_path)} if seed_judgments_path else {}
    seeded_n = 0
    for q in questions:
        qid = q["id"]
        if q.get("answerable", True) and qid not in done_ids and qid in seed_by_id:
            append_jsonl(out_path, seed_by_id[qid])
            done_ids.add(qid)
            seeded_n += 1

    todo = [
        q for q in questions
        if q.get("answerable", True)
        and q["id"] not in done_ids
        and q["id"] in s1_by_id
        and s1_by_id[q["id"]].get("status") != "llm_error"
        and (s1_by_id[q["id"]].get("answer") or "").strip()
    ]
    logger.info("Stage 2 (Judge %s): already_done=%d (seeded=%d), todo=%d", judge_model, len(done_ids), seeded_n, len(todo))
    if not todo:
        return out_path

    client = ollama.Client(host=ollama_host)
    try:
        for idx, q in enumerate(todo, 1):
            qid = q["id"]
            cand = s1_by_id[qid]["answer"][:2000]
            ref = str(q.get("ref") or q.get("reference_answer") or "")
            prompt = JUDGE_PROMPT.format(q=q["q"], ref=ref, a=cand)

            parsed: Optional[Dict[str, Any]] = None
            for _ in range(3):
                try:
                    resp = client.chat(
                        model=judge_model,
                        messages=[{"role": "user", "content": prompt}],
                        format="json",
                        options={"temperature": 0, "seed": SEED},
                    )
                    data = json.loads(resp["message"]["content"])
                    sc = int(data["score"])
                    if sc in (0, 1, 2):
                        parsed = {"score": sc, "reason": str(data.get("reason", ""))[:120]}
                        break
                except Exception:
                    continue

            if parsed is None:
                logger.warning("[%s] judge failed after retries", qid)
                continue

            append_jsonl(
                out_path,
                {
                    "id": qid,
                    "score": parsed["score"],
                    "correctness_judge": parsed["score"] / 2.0,
                    "reason": parsed["reason"],
                },
            )
            if idx % 10 == 0 or idx == len(todo):
                logger.info("Stage 2 progress: %d/%d judged", idx, len(todo))
    finally:
        unload_ollama_model(judge_model, host=ollama_host)

    return out_path


# ---------------------------------------------------------------------------
# Stage 3: Retrieval IR Metrics & Calibrated Softmax NLI Faithfulness
# ---------------------------------------------------------------------------

def _parent_pages(parent: Dict[str, Any]) -> Set[int]:
    min_p = parent.get("min_page_no", parent.get("page_start"))
    max_p = parent.get("max_page_no", parent.get("page_end", min_p))
    if min_p is None or max_p is None:
        return set()
    return set(range(int(min_p), int(max_p) + 1))


def resolve_gold_parents(q: Dict[str, Any], parents: List[Dict[str, Any]]) -> List[str]:
    """Resolve ground-truth parent_id(s) for a benchmark question from data/parents.json."""
    exp_chs = set(q.get("expected_chapters") or [])
    if not exp_chs and q.get("expected_chapter") is not None:
        exp_chs = {int(q["expected_chapter"])}
    gold_pages = {int(p) for p in (q.get("gold_pages") or q.get("printed_page") or [])}
    exp_sec = str(q.get("expected_section") or "").lower()
    exp_sec_nums = set(re.findall(r"\d+\.\d+(?:\.\d+)?", exp_sec))

    if not gold_pages and not exp_chs:
        return []

    page_hits: List[Tuple[str, Dict[str, Any]]] = []
    for p in parents:
        pid = p["parent_id"]
        ch = p.get("chapter_no")
        ch_norm = 0 if ch is None else int(ch)
        if exp_chs and ch_norm not in exp_chs:
            continue
        p_pages = _parent_pages(p)
        if gold_pages and (p_pages & gold_pages):
            page_hits.append((pid, p))

    if not page_hits:
        return []

    if exp_sec_nums:
        sec_hits = []
        covered_by_sec: Set[int] = set()
        for pid, p in page_hits:
            st = str(p.get("section_title") or "").lower()
            st_nums = set(re.findall(r"\d+\.\d+(?:\.\d+)?", st))
            if st_nums & exp_sec_nums:
                sec_hits.append(pid)
                covered_by_sec |= (_parent_pages(p) & gold_pages)
        if sec_hits and (not gold_pages or gold_pages <= covered_by_sec):
            return sec_hits

    return [pid for pid, _ in page_hits]


def compute_question_ir_metrics(
    q: Dict[str, Any],
    retrieved_k10: List[Dict[str, Any]],
    gold_parent_ids: List[str],
    ks: List[int] = KS,
) -> Dict[str, float]:
    """Compute deduplicated Hit@K, Precision@K, Parent/Page Recall@K, MRR@K, and NDCG@K."""
    from src.rag.evaluation.retrieval_metrics import compute_ndcg_at_k

    gold_pages = {int(p) for p in (q.get("gold_pages") or q.get("printed_page") or [])}
    gold_parent_set = set(gold_parent_ids)

    seen: Set[str] = set()
    unique_hits: List[Tuple[str, Set[int]]] = []
    for h in retrieved_k10:
        pid = str(h.get("parent_id") or "")
        if not pid or pid in seen:
            continue
        seen.add(pid)
        unique_hits.append((pid, _parent_pages(h)))

    grades: List[int] = []
    rel_flags: List[bool] = []
    for pid, p_pages in unique_hits:
        in_parent = pid in gold_parent_set
        in_page = bool(gold_pages & p_pages)
        is_rel = in_parent or in_page
        rel_flags.append(is_rel)
        if in_parent and in_page:
            grades.append(3)
        elif is_rel:
            grades.append(2)
        else:
            grades.append(0)

    n_ideal = max(1, len(gold_parent_set))
    ideal_grades = [3] * n_ideal

    out: Dict[str, float] = {}
    for k in ks:
        top_hits = unique_hits[:k]
        top_rel = rel_flags[:k]
        n_rel = sum(1 for r in top_rel if r)
        out[f"hit@{k}"] = 1.0 if n_rel > 0 else 0.0
        out[f"precision@{k}"] = n_rel / k

        matched_parents = {pid for (pid, _), r in zip(top_hits, top_rel) if r and pid in gold_parent_set}
        parent_rec = (len(matched_parents) / len(gold_parent_set)) if gold_parent_set else 0.0

        cov_pages: Set[int] = set()
        for _, p_pages in top_hits:
            cov_pages |= (p_pages & gold_pages)
        page_rec = (len(cov_pages) / len(gold_pages)) if gold_pages else float(bool(matched_parents))

        out[f"parent_recall@{k}"] = parent_rec
        out[f"page_recall@{k}"] = page_rec
        out[f"recall@{k}"] = parent_rec if gold_parent_set else page_rec

        first_rank = next((i + 1 for i, r in enumerate(top_rel) if r), None)
        out[f"mrr@{k}"] = (1.0 / first_rank) if first_rank else 0.0
        out[f"ndcg@{k}"] = compute_ndcg_at_k(grades, k=k, ideal_grades=ideal_grades)

    return out


def _softmax(logits: np.ndarray) -> np.ndarray:
    arr = np.asarray(logits, dtype=float)
    if arr.ndim == 1:
        e = np.exp(arr - np.max(arr))
        return e / np.sum(e)
    e = np.exp(arr - np.max(arr, axis=1, keepdims=True))
    return e / np.sum(e, axis=1, keepdims=True)


def clean_response_text(text: str) -> str:
    """Strip inline citation markers, dangling citation lead-ins, HTML tags, and markdown formatting."""
    if not text:
        return ""
    from eval_rag import CIT_TAG_RE

    cit = f"(?:{CIT_TAG_RE.pattern})"
    t = re.sub(r"</?(?:u|sup|sub|b|i|em|strong|p|br|span)[^>]*>", "", text, flags=re.I)
    t = re.sub(
        rf"\(\s*(?:see\s+|sources?:?\s*)?{cit}(?:\s*[,;/]\s*{cit})*\s*\)",
        " ",
        t,
        flags=re.I,
    )
    t = re.sub(
        rf"(\A|[.!?]\s+|\n\s*)(?:according to|based on|per|from|in|see|as (?:stated|shown|described|noted|explained|discussed|defined) in)\s+(?:sources?\s+)?{cit}(?:\s*(?:[,;/]|and|&)\s*{cit})*\s*(?:,\s*)?",
        r"\1",
        t,
        flags=re.I,
    )
    t = re.sub(
        rf"\b(?:according to|based on|per|as (?:stated|shown|described|noted|explained) in)\s+(?:sources?\s+)?{cit}(?:\s*(?:[,;/]|and|&)\s*{cit})*\s*(?:,\s*)?",
        " ",
        t,
        flags=re.I,
    )
    t = CIT_TAG_RE.sub(" ", t)
    t = re.sub(r"\(\s*\)", " ", t)
    t = re.sub(r"(?m)^\s*>+\s?", "", t)
    t = re.sub(r"(?m)^\s*\|?[\s:\-]+\|[\s:\-|]*$", "", t)
    t = re.sub(
        r"(?m)^(\s*\|.*\s\|.*|\s*\|[^|\n]*\s\|)\s*$",
        lambda m: m.group(0).replace("|", " "),
        t,
    )
    t = re.sub(r"[#`]", " ", t)
    t = re.sub(r"(?<!\w)[*_]+|[*_]+(?!\w)", "", t)
    t = re.sub(r",\s*([.!?])", r"\1", t)
    t = re.sub(r"\s+([.,;:!?])", r"\1", t)
    t = re.sub(r",(\s*,)+", ",", t)
    t = re.sub(r"(\A|[.!?]\s+),+\s*", r"\1", t)
    t = re.sub(r"[ \t]+", " ", t).strip()
    if t and t[0].islower():
        t = t[0].upper() + t[1:]
    return t


def _clean_premise_text(text: str) -> str:
    """Normalize OCR line wraps, HTML tags, and markdown formatting in context passages for NLI."""
    if not text:
        return ""
    from src.rag.evaluation.answer_metrics import clean_premise_for_nli

    t = re.sub(r"!\[[^\]]*\]\([^)]*\)", " ", text)
    return clean_premise_for_nli(t)


def _split_clean_claims(answer: str, min_words: int = 4) -> List[str]:
    from src.rag.evaluation.answer_metrics import split_textbook_sentences

    t = clean_response_text(answer)
    claims: List[str] = []
    for raw_line in split_textbook_sentences(t, min_words=min_words):
        s = re.sub(r"^\s*(?:\d+\.|[-*•])\s+", "", raw_line).strip()
        if len(s.split()) >= min_words:
            claims.append(s)
    return claims


def _best_lexical_window(claim: str, premises: List[str]) -> str:
    def _toks(s: str) -> Set[str]:
        return {w for w in re.findall(r"[a-z0-9]+", s.lower()) if w not in _STOPWORDS}

    c_toks = _toks(claim)
    if not c_toks:
        return premises[0]

    def _score(pr: str) -> Tuple[float, float, int, int]:
        p_toks = _toks(pr)
        if not p_toks:
            return (0.0, 0.0, 0, -len(pr))
        inter = len(c_toks & p_toks)
        if inter == 0:
            return (0.0, 0.0, 0, -abs(len(pr) - len(claim)))
        f1 = (2.0 * inter) / (len(c_toks) + len(p_toks))
        recall = inter / len(c_toks)
        return (round(f1, 6), round(recall, 6), inter, -abs(len(pr) - len(claim)))

    return max(premises, key=_score)


def _detect_nli_indices(nli: Any) -> Tuple[int, int, int]:
    cfg = getattr(getattr(nli, "model", None), "config", None)
    id2label = getattr(cfg, "id2label", None) or {}
    if id2label:
        norm = {str(lbl).lower(): int(idx) for idx, lbl in id2label.items()}
    else:
        lmap = getattr(cfg, "label2id", {}) or {}
        norm = {str(lbl).lower(): int(idx) for lbl, idx in lmap.items()}
    return norm.get("entailment", 1), norm.get("contradiction", 0), norm.get("neutral", 2)


def analyze_nli_and_hallucination(
    question: str,
    answer: str,
    ctxs: List[str],
    nli: Any,
    ent_idx: int,
    contra_idx: int,
    nli_cache: Dict[Tuple[str, str], np.ndarray],
    qid: str = "",
    batch_size: int = 8,
    show_progress_bar: bool = False,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Run softmax NLI (entail >= 0.50; contra >= 0.90 on best-overlap window; else neutral)."""
    from eval_rag import (
        context_sentences,
        evaluate_short_answer_faithfulness,
        windows,
    )

    claims = _split_clean_claims(answer, min_words=4)
    if not claims:
        short_res = evaluate_short_answer_faithfulness(
            question, answer, ctxs, nli=nli, ent_idx=ent_idx, nli_cache=nli_cache
        )
        sc = short_res.get("score")
        f_val = float(sc) if sc is not None else 0.0
        nli_ent = f_val
        nli_neu = 1.0 - f_val
        claim_rows = []
        if answer.strip():
            claim_rows.append(
                {
                    "claim_id": f"{qid or 'q'}-c01",
                    "question_id": qid,
                    "question": question,
                    "sentence": clean_response_text(answer),
                    "best_context_window": (ctxs[0][:400] if ctxs else ""),
                    "verdict": "supported" if f_val >= 0.5 else "neutral",
                    "max_p_entail": f_val,
                    "best_overlap_p_contra": 0.0,
                }
            )
        return (
            {
                "n_claims": len(claim_rows),
                "nli_entailed_count": 1 if (claim_rows and f_val >= 0.5) else 0,
                "nli_neutral_count": 1 if (claim_rows and f_val < 0.5) else 0,
                "nli_contradicted_count": 0,
                "nli_entailed": round(nli_ent, 4),
                "nli_neutral": round(nli_neu, 4),
                "nli_contradicted": 0.0,
                "faithfulness_nli": round(nli_ent, 4),
                "has_contradiction": 0.0,
                "short_method": short_res.get("method"),
            },
            claim_rows,
        )

    clean_ctxs = [_clean_premise_text(c) for c in ctxs if (c or "").strip()]
    raw_premises = (
        windows(clean_ctxs, size=180, stride=90)
        + windows(clean_ctxs, size=60, stride=30)
        + context_sentences(clean_ctxs, min_words=4)
    )
    premises = list(dict.fromkeys(p for p in raw_premises if p.strip())) or clean_ctxs or ctxs

    missing: List[Tuple[str, str]] = []
    for cl in claims:
        for pr in premises:
            pair = (pr, cl)
            if pair not in nli_cache:
                missing.append(pair)
    if missing:
        logits = np.asarray(nli.predict(missing, batch_size=batch_size, show_progress_bar=show_progress_bar))
        probs = _softmax(logits)
        for pair, row_probs in zip(missing, probs):
            nli_cache[pair] = row_probs

    entailed_n = 0
    contra_n = 0
    neutral_n = 0
    claim_rows: List[Dict[str, Any]] = []

    for c_idx, cl in enumerate(claims, 1):
        max_p_ent = max(float(nli_cache[(pr, cl)][ent_idx]) for pr in premises)
        best_pr = _best_lexical_window(cl, premises)
        best_p_contra = float(nli_cache[(best_pr, cl)][contra_idx])

        if max_p_ent >= 0.50:
            verdict = "supported"
            entailed_n += 1
        elif best_p_contra >= 0.90:
            verdict = "contradicted"
            contra_n += 1
        else:
            verdict = "neutral"
            neutral_n += 1

        claim_rows.append(
            {
                "claim_id": f"{qid or 'q'}-c{c_idx:02d}",
                "question_id": qid,
                "question": question,
                "sentence": cl,
                "best_context_window": best_pr[:500],
                "verdict": verdict,
                "max_p_entail": round(max_p_ent, 4),
                "best_overlap_p_contra": round(best_p_contra, 4),
            }
        )

    n_claims = len(claims)
    ent_rate = round(entailed_n / n_claims, 4)
    neu_rate = round(neutral_n / n_claims, 4)
    con_rate = round(contra_n / n_claims, 4)
    return (
        {
            "n_claims": n_claims,
            "nli_entailed_count": entailed_n,
            "nli_neutral_count": neutral_n,
            "nli_contradicted_count": contra_n,
            "nli_entailed": ent_rate,
            "nli_neutral": neu_rate,
            "nli_contradicted": con_rate,
            "faithfulness_nli": ent_rate,
            "has_contradiction": 1.0 if contra_n > 0 else 0.0,
            "short_method": None,
        },
        claim_rows,
    )


def run_stage3_metrics(
    questions: List[Dict[str, Any]],
    work_dir: str = DEFAULT_WORK_DIR,
    parents_path: str = "data/parents.json",
) -> str:
    """Compute uncapped IR metrics and calibrated NLI Entailed/Neutral/Contradicted metrics."""
    from sentence_transformers import CrossEncoder
    from eval_rag import REFUSE_RE

    parents = json.loads(Path(parents_path).read_text(encoding="utf-8"))
    s1_by_id = {r["id"]: r for r in read_jsonl(os.path.join(work_dir, "stage1_outputs.jsonl"))}
    s2_by_id = {r["id"]: r for r in read_jsonl(os.path.join(work_dir, "stage2_judgments.jsonl"))}

    logger.info("Loading NLI model (%s, max_length=512) …", NLI_MODEL)
    nli = CrossEncoder(NLI_MODEL, device="cpu", max_length=512)
    ent_idx, contra_idx, _ = _detect_nli_indices(nli)
    nli_cache: Dict[Tuple[str, str], np.ndarray] = {}

    rows: List[Dict[str, Any]] = []
    all_claims: List[Dict[str, Any]] = []
    try:
        for idx, q in enumerate(questions, 1):
            qid = q["id"]
            s1 = s1_by_id.get(qid, {})
            s2 = s2_by_id.get(qid, {})
            answer = (s1.get("answer") or "").strip()
            ctxs = s1.get("contexts") or []
            status = s1.get("status", "missing")
            answerable = bool(q.get("answerable", True))
            refused = bool(REFUSE_RE.search(answer)) or status == "abstained"

            row: Dict[str, Any] = {
                "id": qid,
                "answerable": answerable,
                "status": status,
                "latency_ms": float(s1.get("latency_ms") or 0.0),
            }

            if qid not in s1_by_id or status == "missing":
                row["eval_status"] = "missing_output"
                rows.append(row)
                continue

            if status in ("error", "llm_error"):
                row["eval_status"] = "llm_error"
                rows.append(row)
                continue

            if not isinstance(answer, str) or not answer.strip():
                row["eval_status"] = "invalid_answer"
                rows.append(row)
                continue

            if not answerable:
                row["eval_status"] = "abstained" if refused else "hallucinated_unanswerable"
                row["unanswerable_refusal_rate"] = 1.0 if refused else 0.0
                row["unanswerable_hallucination_rate"] = 0.0 if refused else 1.0
                rows.append(row)
                continue

            gold_pids = resolve_gold_parents(q, parents)
            row.update(compute_question_ir_metrics(q, s1.get("retrieved_k10") or [], gold_pids, ks=KS))

            if refused:
                row["eval_status"] = "false_refusal"
                row["false_refusal_rate"] = 1.0
                row["correctness_judge"] = s2.get("correctness_judge")
                rows.append(row)
                continue

            row["eval_status"] = "evaluated"
            row["false_refusal_rate"] = 0.0
            row["correctness_judge"] = s2.get("correctness_judge")
            nli_res, claim_rows = analyze_nli_and_hallucination(
                q["q"], answer, ctxs, nli, ent_idx, contra_idx, nli_cache, qid=qid
            )
            row.update(nli_res)
            all_claims.extend(claim_rows)
            rows.append(row)

            if idx % 10 == 0 or idx == len(questions):
                logger.info("Stage 3 progress: %d/%d", idx, len(questions))
    finally:
        del nli
        gc.collect()

    os.makedirs(work_dir, exist_ok=True)
    out_path = os.path.join(work_dir, "stage3_metrics.json")
    Path(out_path).write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")

    claims_path = os.path.join(work_dir, "stage3_claims.jsonl")
    with open(claims_path, "w", encoding="utf-8") as f:
        for cr in all_claims:
            f.write(json.dumps(cr, ensure_ascii=False) + "\n")

    logger.info("Stage 3 saved %d metric rows and %d claim verdicts -> %s", len(rows), len(all_claims), work_dir)
    return out_path


# ---------------------------------------------------------------------------
# Stage 4: Local RAGAS Evaluation (External Judge + Citation Cleanup)
# ---------------------------------------------------------------------------

def _extract_ragas_row(qid: str, rd: Dict[str, Any]) -> Dict[str, Any]:
    """Normalize one RAGAS result row into rounded floats or None."""
    def _safe(key: str) -> Optional[float]:
        v = rd.get(key)
        if v is None:
            return None
        try:
            f = float(v)
            return None if f != f else round(f, 4)
        except (TypeError, ValueError):
            return None

    row = {
        "id": qid,
        "ragas_faithfulness": _safe("faithfulness"),
        "ragas_answer_relevancy": _safe("answer_relevancy"),
        "ragas_context_precision": _safe("context_precision"),
        "ragas_context_recall": _safe("context_recall"),
        "ragas_answer_correctness": _safe("answer_correctness"),
    }
    vals = [row[k] for k in row if k != "id" and row[k] is not None]
    row["ragas_mean"] = round(sum(vals) / len(vals), 4) if vals else None
    return row


def run_stage4_ragas(
    questions: List[Dict[str, Any]],
    work_dir: str = DEFAULT_WORK_DIR,
    batch_size: int = 5,
    timeout: int = 300,
    max_workers: int = 2,
    ragas_llm: Optional[str] = JUDGE_MODEL,
    reuse_gemma_ragas: bool = False,
    seed_ragas_path: str = DEFAULT_SEED_RAGAS,
) -> str:
    """Run local RAGAS 5 metrics with external judge and cleaned citation formatting."""
    from src.rag.config import load_config

    cfg = load_config()
    raw_cfg = cfg.raw if hasattr(cfg, "raw") else cfg
    gen_model = raw_cfg.get("LLM_MODEL", "gemma3:4b")
    judge_model = ragas_llm or JUDGE_MODEL
    ollama_host = raw_cfg.get("OLLAMA_HOST", "http://localhost:11434")
    emb_model = raw_cfg.get("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")

    s1_by_id = {r["id"]: r for r in read_jsonl(os.path.join(work_dir, "stage1_outputs.jsonl"))}
    prog_path = os.path.join(work_dir, "stage4_ragas_progress.jsonl")
    meta_path = os.path.join(work_dir, "stage4_ragas_meta.json")
    prog_p = Path(prog_path)
    meta_p = Path(meta_path)

    prev_meta: Dict[str, Any] = {}
    if meta_p.exists():
        try:
            prev_meta = json.loads(meta_p.read_text(encoding="utf-8"))
        except Exception:
            prev_meta = {}

    if reuse_gemma_ragas:
        judge_model = f"{gen_model} (self-judged)"
        if not prog_p.exists() and Path(seed_ragas_path).exists():
            shutil.copy2(seed_ragas_path, prog_p)
            logger.info("Reused v1 gemma3:4b RAGAS progress -> %s", prog_path)
    elif prog_p.exists():
        prev_judge = prev_meta.get("ragas_llm")
        if not prev_judge or prev_judge != judge_model:
            safe_tag = re.sub(r"[^a-zA-Z0-9._-]+", "_", str(prev_judge or "unknown"))
            archive_p = Path(work_dir) / f"stage4_ragas_progress.{safe_tag}.bak.jsonl"
            if not archive_p.exists():
                shutil.copy2(prog_p, archive_p)
            prog_p.unlink()
            logger.info(
                "Archived previous Stage 4 RAGAS progress (judge=%s) -> %s and reset for judge=%s",
                prev_judge or "unknown",
                archive_p,
                judge_model,
            )

    os.makedirs(work_dir, exist_ok=True)
    meta_p.write_text(
        json.dumps(
            {
                "ragas_llm": judge_model,
                "self_judged": judge_model.startswith(gen_model),
                "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    existing_s4 = [r for r in read_jsonl(prog_path) if r.get("ragas_mean") is not None]
    if prog_p.exists() and len(existing_s4) != len(read_jsonl(prog_path)):
        with open(prog_p, "w", encoding="utf-8") as f:
            for r in existing_s4:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    done_ids = {r["id"] for r in existing_s4}
    todo: List[Dict[str, Any]] = []
    for q in questions:
        qid = q["id"]
        if not q.get("answerable", True) or qid in done_ids:
            continue
        s1 = s1_by_id.get(qid)
        if not s1 or s1.get("status") in ("error", "llm_error", "skipped_unanswerable"):
            continue
        ans_clean = clean_response_text((s1.get("answer") or "").strip())
        ctxs = s1.get("contexts") or []
        ref = str(q.get("ref") or q.get("reference_answer") or "").strip()
        if ans_clean and ctxs and ref:
            todo.append(
                {
                    "id": qid,
                    "user_input": q["q"],
                    "response": ans_clean,
                    "retrieved_contexts": ctxs,
                    "reference": ref,
                }
            )

    logger.info("Stage 4 (RAGAS judge=%s): already_done=%d, todo=%d", judge_model, len(done_ids), len(todo))
    if not todo or reuse_gemma_ragas:
        return prog_path

    from datasets import Dataset
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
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

    chat = ChatOllama(model=judge_model, base_url=ollama_host, temperature=0.0, seed=SEED, num_ctx=8192, format="json")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        eval_llm = LangchainLLMWrapper(chat)
        eval_emb = LangchainEmbeddingsWrapper(HuggingFaceEmbeddings(model_name=emb_model))

    run_config = RunConfig(timeout=timeout, max_retries=3, max_wait=60, max_workers=max_workers)
    metrics_list = [faithfulness, answer_relevancy, context_precision, context_recall, answer_correctness]

    def _eval_chunk(chunk_items: List[Dict[str, Any]]) -> None:
        ds = Dataset.from_dict(
            {
                "user_input": [c["user_input"] for c in chunk_items],
                "response": [c["response"] for c in chunk_items],
                "retrieved_contexts": [c["retrieved_contexts"] for c in chunk_items],
                "reference": [c["reference"] for c in chunk_items],
            }
        )
        res = evaluate(dataset=ds, metrics=metrics_list, llm=eval_llm, embeddings=eval_emb, run_config=run_config)
        df = res.to_pandas()
        for pos, (_, row) in enumerate(df.iterrows()):
            append_jsonl(prog_path, _extract_ragas_row(chunk_items[pos]["id"], row.to_dict()))

    try:
        step = max(1, batch_size)
        for start in range(0, len(todo), step):
            chunk = todo[start : start + step]
            logger.info("Stage 4 batch: items %d-%d of %d …", start + 1, start + len(chunk), len(todo))
            try:
                _eval_chunk(chunk)
            except Exception as batch_exc:
                if len(chunk) <= 1:
                    logger.error("Stage 4 item %s failed (%s)", chunk[0]["id"], batch_exc)
                    continue
                logger.warning("Stage 4 batch failed (%s); falling back per item", batch_exc)
                for single in chunk:
                    try:
                        _eval_chunk([single])
                    except Exception as item_exc:
                        logger.error("Stage 4 item %s failed (%s)", single["id"], item_exc)
    finally:
        unload_ollama_model(judge_model, host=ollama_host)

    return prog_path


# ---------------------------------------------------------------------------
# Stage 5: Reports (Summary Markdown + Reproducible `EVAL_REPORT.md`)
# ---------------------------------------------------------------------------

def _wilson_ci(successes: int, total: int, z: float = 1.959963984540054) -> Optional[Dict[str, Any]]:
    """Compute exact 95% Wilson score interval for a binary proportion."""
    if total <= 0:
        return None
    p = successes / total
    z2 = z * z
    denom = 1.0 + z2 / total
    center = (p + z2 / (2.0 * total)) / denom
    margin = (z * math.sqrt((p * (1.0 - p) / total) + (z2 / (4.0 * total * total)))) / denom
    return {
        "mean": round(p, 4),
        "ci95": [round(max(0.0, center - margin), 4), round(min(1.0, center + margin), 4)],
        "n": int(total),
        "k": int(successes),
        "ci_method": "wilson",
    }


def _bootstrap_ci(values: List[float], B: int = 2000) -> Optional[Dict[str, Any]]:
    arr = np.asarray([float(v) for v in values if v is not None and float(v) == float(v)], dtype=float)
    if len(arr) == 0:
        return None
    if len(arr) == 1:
        v = round(float(arr[0]), 4)
        return {"mean": v, "ci95": [v, v], "n": 1, "ci_method": "bootstrap"}
    rng = np.random.default_rng(SEED)
    means = rng.choice(arr, size=(B, len(arr))).mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {
        "mean": round(float(arr.mean()), 4),
        "ci95": [round(float(lo), 4), round(float(hi), 4)],
        "n": int(len(arr)),
        "ci_method": "bootstrap",
    }


def _stat(rows: List[Dict[str, Any]], key: str, binary: bool = False) -> Optional[Dict[str, Any]]:
    vals = [float(r[key]) for r in rows if r.get(key) is not None and float(r[key]) == float(r[key])]
    if not vals:
        return None
    if binary and all(v in (0.0, 1.0) for v in vals):
        return _wilson_ci(int(sum(vals)), len(vals))
    return _bootstrap_ci(vals)


def _fmt_pct(stat: Optional[Dict[str, Any]], with_n: bool = False) -> str:
    if not stat:
        return "N/A"
    base = f"{stat['mean'] * 100:.2f}%"
    return f"{base} (n={stat['n']})" if with_n else base


def _capture_config_snapshot() -> Dict[str, Any]:
    """Capture frozen/current RAG runtime config fields cleanly for provenance."""
    try:
        from src.rag.config import load_config

        cfg = load_config()
        raw = cfg.raw if hasattr(cfg, "raw") else dict(cfg)
        keys = (
            "LLM_MODEL",
            "TEMPERATURE",
            "SEED",
            "NUM_CTX",
            "EMBEDDING_MODEL",
            "RETRIEVAL_MODE",
            "TOP_K",
            "CANDIDATE_POOL_SIZE",
            "MAX_PARENTS",
            "MAX_CONTEXT_WORDS",
            "LABEL_MATCH_BOOST",
            "SECTION_EXAMPLE_BOOST",
            "RERANKER_ENABLED",
            "RERANKER_MODEL",
            "RERANKER_WEIGHT",
            "RERANKER_TOP_PARENTS",
            "VERIFIER_ENABLED",
            "VERIFIER_MAX_REPAIRS",
        )
        return {k: raw.get(k) for k in keys if k in raw}
    except Exception:
        return {}


def _capture_git_ollama_provenance() -> Dict[str, Any]:
    def _run_out(cmd: List[str]) -> str:
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=10)
            return (r.stdout or "").strip()
        except Exception:
            return "unavailable"

    return {
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "git_commit": _run_out(["git", "rev-parse", "HEAD"]),
        "git_status": _run_out(["git", "status", "--short"]) or "clean",
        "ollama_gemma3_4b": _run_out(["ollama", "show", "gemma3:4b"]),
        "ollama_llama3_1": _run_out(["ollama", "show", "llama3.1:latest"]),
    }


def generate_fr_markdown(
    questions: List[Dict[str, Any]],
    work_dir: str = DEFAULT_WORK_DIR,
    report_path: str = DEFAULT_REPORT_PATH,
    testset_path: str = DEFAULT_TESTSET,
    baseline_summary_path: Optional[str] = None,
    results_md_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Aggregate v2 metrics and write summary markdown, `EVAL_REPORT.md`, and optional `RESULTS.md`."""
    s3_rows = json.loads(Path(os.path.join(work_dir, "stage3_metrics.json")).read_text(encoding="utf-8"))
    s4_rows = read_jsonl(os.path.join(work_dir, "stage4_ragas_progress.jsonl"))
    s4_by_id = {r["id"]: r for r in s4_rows}

    meta_p = Path(os.path.join(work_dir, "stage4_ragas_meta.json"))
    ragas_meta = json.loads(meta_p.read_text(encoding="utf-8")) if meta_p.exists() else {}
    ragas_judge = ragas_meta.get("ragas_llm", "not run")

    gate_p = Path(os.path.join(work_dir, "gate1_retrieval_check.json"))
    gate_info = json.loads(gate_p.read_text(encoding="utf-8")) if gate_p.exists() else None

    merged: List[Dict[str, Any]] = []
    for row in s3_rows:
        item = dict(row)
        item.update(s4_by_id.get(item["id"], {}))
        merged.append(item)

    ans_rows = [r for r in merged if r.get("answerable")]
    eval_rows = [r for r in ans_rows if r.get("eval_status") == "evaluated"]
    unans_rows = [r for r in merged if not r.get("answerable")]
    unans_valid = [r for r in unans_rows if r.get("eval_status") not in ("llm_error", "missing_output", "invalid_answer")]
    missing_rows = [r for r in merged if r.get("eval_status") == "missing_output"]
    invalid_rows = [r for r in merged if r.get("eval_status") == "invalid_answer"]
    err_rows = [r for r in merged if r.get("eval_status") == "llm_error"]
    false_refusal_rows = [r for r in ans_rows if r.get("eval_status") == "false_refusal"]

    ret_keys = (
        ("Hit@1", "hit@1"),
        ("Hit@3", "hit@3"),
        ("Hit@4", "hit@4"),
        ("Hit@10", "hit@10"),
        ("Precision@1", "precision@1"),
        ("Page Recall@4", "page_recall@4"),
        ("Page Recall@10", "page_recall@10"),
        ("Parent Recall@4", "parent_recall@4"),
        ("Parent Recall@10", "parent_recall@10"),
        ("MRR@4", "mrr@4"),
        ("MRR@10", "mrr@10"),
        ("NDCG@4", "ndcg@4"),
        ("NDCG@10", "ndcg@10"),
    )
    binary_ret_keys = {"hit@1", "hit@3", "hit@4", "hit@5", "hit@10", "precision@1"}
    ret_stats = {key: _stat(ans_rows, key, binary=(key in binary_ret_keys)) for _, key in ret_keys}

    total_claims = 0
    total_ent_claims = 0
    total_neu_claims = 0
    total_con_claims = 0
    for r in eval_rows:
        n_cl = int(r.get("n_claims") or 0)
        if n_cl <= 0:
            continue
        ent_c = r.get("nli_entailed_count")
        neu_c = r.get("nli_neutral_count")
        con_c = r.get("nli_contradicted_count")
        if ent_c is None and r.get("nli_entailed") is not None:
            ent_c = round(float(r["nli_entailed"]) * n_cl)
        if neu_c is None and r.get("nli_neutral") is not None:
            neu_c = round(float(r["nli_neutral"]) * n_cl)
        if con_c is None and r.get("nli_contradicted") is not None:
            con_c = round(float(r["nli_contradicted"]) * n_cl)
        total_claims += n_cl
        total_ent_claims += int(ent_c or 0)
        total_neu_claims += int(neu_c or 0)
        total_con_claims += int(con_c or 0)

    gen_stats = {
        "nli_entailed": _stat(eval_rows, "nli_entailed"),
        "nli_neutral": _stat(eval_rows, "nli_neutral"),
        "nli_contradicted": _stat(eval_rows, "nli_contradicted"),
        "nli_micro_entailed": _wilson_ci(total_ent_claims, total_claims),
        "nli_micro_neutral": _wilson_ci(total_neu_claims, total_claims),
        "nli_micro_contradicted": _wilson_ci(total_con_claims, total_claims),
        "answer_correctness_judge": _stat(eval_rows, "correctness_judge"),
        "ragas_answer_relevancy": _stat(eval_rows, "ragas_answer_relevancy"),
        "ragas_answer_correctness": _stat(eval_rows, "ragas_answer_correctness"),
        "unanswerable_hallucination_rate": _stat(unans_valid, "unanswerable_hallucination_rate", binary=True),
        "unanswerable_refusal_rate": _stat(unans_valid, "unanswerable_refusal_rate", binary=True),
        "false_refusal_rate": _stat(
            [r for r in ans_rows if r.get("false_refusal_rate") is not None],
            "false_refusal_rate",
            binary=True,
        ),
    }

    ragas_metrics = (
        ("Faithfulness", "ragas_faithfulness"),
        ("Answer Relevancy", "ragas_answer_relevancy"),
        ("Context Precision", "ragas_context_precision"),
        ("Context Recall", "ragas_context_recall"),
        ("Answer Correctness", "ragas_answer_correctness"),
    )
    ragas_stats = {k: _stat(eval_rows, k) for _, k in ragas_metrics}
    ragas_failed = sum(1 for r in eval_rows if any(r.get(k) is None for _, k in ragas_metrics)) if s4_rows else 0

    lat_s = [float(r["latency_ms"]) / 1000.0 for r in merged if (r.get("latency_ms") or 0) > 0]
    latency = {
        "p50_s": round(float(np.percentile(lat_s, 50)), 2) if lat_s else 0.0,
        "p95_s": round(float(np.percentile(lat_s, 95)), 2) if lat_s else 0.0,
        "n": len(lat_s),
    }

    buckets = {
        "retrieval_miss_at_4": [r["id"] for r in ans_rows if r.get("hit@4") == 0.0],
        "low_nli_entailment": [r["id"] for r in eval_rows if (r.get("nli_entailed") or 0.0) < 0.7],
        "nli_contradiction": [r["id"] for r in eval_rows if (r.get("nli_contradicted") or 0.0) > 0.0],
        "judge_partial_or_wrong": [r["id"] for r in eval_rows if (r.get("correctness_judge") or 0.0) < 1.0],
        "pipeline_llm_error": [r["id"] for r in err_rows],
        "missing_output": [r["id"] for r in missing_rows],
        "invalid_answer": [r["id"] for r in invalid_rows],
        "false_refusal": [r["id"] for r in false_refusal_rows],
    }

    gap_rows = []
    for r in eval_rows:
        nli_v = r.get("nli_entailed")
        rag_v = r.get("ragas_faithfulness")
        if nli_v is not None and rag_v is not None:
            gap_rows.append(
                {
                    "id": r["id"],
                    "nli_entailed": round(float(nli_v), 4),
                    "ragas_faithfulness": round(float(rag_v), 4),
                    "abs_gap": round(abs(float(nli_v) - float(rag_v)), 4),
                }
            )
    gap_rows.sort(key=lambda x: -x["abs_gap"])

    summary = {
        "total_questions": len(questions),
        "answerable_questions": len(ans_rows),
        "evaluated_answerable_questions": len(eval_rows),
        "unanswerable_questions": len(unans_valid),
        "total_claims": total_claims,
        "testset_path": testset_path,
        "benchmark_sha256": _file_sha256(testset_path),
        "question_ids": [q["id"] for q in questions],
        "status_counts": {
            "evaluated_answerable": len(eval_rows),
            "abstained_unanswerable": sum(1 for r in unans_rows if r.get("eval_status") == "abstained"),
            "hallucinated_unanswerable": sum(1 for r in unans_rows if r.get("eval_status") == "hallucinated_unanswerable"),
            "false_refusal": len(false_refusal_rows),
            "missing_output": len(missing_rows),
            "invalid_answer": len(invalid_rows),
            "llm_error": len(err_rows),
        },
        "llm_error_count": len(err_rows),
        "missing_output_count": len(missing_rows),
        "invalid_answer_count": len(invalid_rows),
        "retrieval": {k: (v["mean"] if v else None) for k, v in ret_stats.items()},
        "generation": {k: (v["mean"] if v else None) for k, v in gen_stats.items()},
        "overall_ragas": {k: (v["mean"] if v else None) for k, v in ragas_stats.items()},
        "retrieval_ci": {k: v for k, v in ret_stats.items() if v is not None},
        "generation_ci": {k: v for k, v in gen_stats.items() if v is not None},
        "ragas_ci": {k: v for k, v in ragas_stats.items() if v is not None},
        "ragas_judge": ragas_judge,
        "ragas_failed_count": ragas_failed,
        "latency_s": latency,
        "failure_buckets": buckets,
        "config_snapshot": _capture_config_snapshot(),
        "provenance": _capture_git_ollama_provenance(),
    }

    os.makedirs(work_dir, exist_ok=True)
    Path(os.path.join(work_dir, "summary.json")).write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # 1. Crisp, numbers-only summary report
    fr_lines = [f"# RAG Evaluation v2 (`N = {len(questions)}`)", "", "## Retrieval"]
    for label, key in ret_keys:
        fr_lines.append(f"- {label} = {_fmt_pct(ret_stats[key], with_n=True)}")

    fr_lines.extend([
        "",
        "## Generation",
        f"- Faithfulness (NLI Entailed) = {_fmt_pct(gen_stats['nli_entailed'], with_n=True)}",
        f"- NLI Neutral = {_fmt_pct(gen_stats['nli_neutral'], with_n=True)}",
        f"- Hallucination Detection (NLI Contradicted) = {_fmt_pct(gen_stats['nli_contradicted'], with_n=True)}",
    ])
    if total_claims > 0:
        fr_lines.extend([
            f"- Micro NLI Entailed (claims) = {_fmt_pct(gen_stats['nli_micro_entailed'], with_n=True)}",
            f"- Micro NLI Neutral (claims) = {_fmt_pct(gen_stats['nli_micro_neutral'], with_n=True)}",
            f"- Micro NLI Contradicted (claims) = {_fmt_pct(gen_stats['nli_micro_contradicted'], with_n=True)}",
        ])
    fr_lines.extend([
        f"- Answer Correctness (Judge) = {_fmt_pct(gen_stats['answer_correctness_judge'], with_n=True)}",
        f"- Answer Relevance (RAGAS) = {_fmt_pct(gen_stats['ragas_answer_relevancy'], with_n=True)}",
        f"- Answer Correctness (RAGAS) = {_fmt_pct(gen_stats['ragas_answer_correctness'], with_n=True)}",
        f"- Hallucination Detection (Unanswerable) = {_fmt_pct(gen_stats['unanswerable_hallucination_rate'], with_n=True)}",
        "",
        f"## RAGAS (`judge={ragas_judge}`)",
    ])
    for label, key in ragas_metrics:
        fr_lines.append(f"- {label} = {_fmt_pct(ragas_stats[key], with_n=True)}")
    fr_lines.append("")
    Path(report_path).write_text("\n".join(fr_lines), encoding="utf-8")

    # 2. Full reproducible `EVAL_REPORT.md` (and optional `RESULTS.md`)
    def _ci_str(st: Optional[Dict[str, Any]]) -> str:
        if not st:
            return "N/A"
        method = st.get("ci_method")
        tag = "Wilson" if method == "wilson" else ("Bootstrap" if method else "")
        suffix = f" (n={st['n']}, {tag})" if tag else f" (n={st['n']})"
        return f"**{st['mean']*100:.2f}%** `[{st['ci95'][0]*100:.2f}%, {st['ci95'][1]*100:.2f}%]`{suffix}"

    prov = summary["provenance"]
    cfg_snap = summary["config_snapshot"]
    rep_lines = [
        f"# TextbookRAG Evaluation Report (`{testset_path}`, `N = {len(questions)}`)",
        "",
        "## Provenance & System Setup",
        f"- Timestamp (UTC): `{prov['timestamp_utc']}`",
        f"- Benchmark: `{testset_path}` (`sha256: {summary['benchmark_sha256']}`)",
        f"- Question counts: `{len(questions)}` total (`{len(ans_rows)}` answerable, `{len(eval_rows)}` evaluated, `{len(unans_valid)}` unanswerable, `{len(false_refusal_rows)}` false_refusal, `{len(err_rows)}` llm_error, `{len(missing_rows)}` missing_output, `{len(invalid_rows)}` invalid_answer)",
        f"- Git commit: `{prov['git_commit']}` (status: `{prov['git_status']}`)",
        "- Decoding settings: `TEMPERATURE = 0.0`, `SEED = 42`, `NUM_CTX = 8192`",
        f"- Runtime config: `{json.dumps(cfg_snap, sort_keys=True)}`" if cfg_snap else "- Retrieval: `hybrid` (`BAAI/bge-small-en-v1.5` + BM25 + RRF k=60 + Label Boost + `ms-marco-MiniLM-L-6-v2`)",
        f"- Judge models: Correctness = `{JUDGE_MODEL}`, NLI = `{NLI_MODEL}` (`max_length=512`, `softmax` over `id2label`), RAGAS = `{ragas_judge}`",
        "",
        "## Headline Results",
        "",
        "| Metric | Score `[95% CI]` |",
        "|---|---|",
        f"| `Hit@1` | {_ci_str(ret_stats['hit@1'])} |",
        f"| `Hit@3` | {_ci_str(ret_stats['hit@3'])} |",
        f"| `Hit@4` | {_ci_str(ret_stats['hit@4'])} |",
        f"| `Hit@10` (uncapped) | {_ci_str(ret_stats['hit@10'])} |",
        f"| `Precision@1` | {_ci_str(ret_stats['precision@1'])} |",
        f"| `Page Recall@4` | {_ci_str(ret_stats['page_recall@4'])} |",
        f"| `MRR@4` | {_ci_str(ret_stats['mrr@4'])} |",
        f"| `NDCG@4` | {_ci_str(ret_stats['ndcg@4'])} |",
        f"| `Answer Correctness (Judge)` | {_ci_str(gen_stats['answer_correctness_judge'])} |",
        f"| `NLI Entailed (Macro)` | {_ci_str(gen_stats['nli_entailed'])} |",
        f"| `NLI Neutral (Macro)` | {_ci_str(gen_stats['nli_neutral'])} |",
        f"| `NLI Contradicted (Macro)` | {_ci_str(gen_stats['nli_contradicted'])} |",
    ]
    if total_claims > 0:
        rep_lines.extend([
            f"| `NLI Entailed (Micro, claims)` | {_ci_str(gen_stats['nli_micro_entailed'])} |",
            f"| `NLI Neutral (Micro, claims)` | {_ci_str(gen_stats['nli_micro_neutral'])} |",
            f"| `NLI Contradicted (Micro, claims)` | {_ci_str(gen_stats['nli_micro_contradicted'])} |",
        ])
    rep_lines.extend([
        f"| `Unanswerable Refusal Rate` | {_ci_str(gen_stats['unanswerable_refusal_rate'])} |",
        f"| `False Refusal Rate` | {_ci_str(gen_stats['false_refusal_rate'])} |",
        f"| `Latency P50 / P95` | `{latency['p50_s']}s / {latency['p95_s']}s` (n={latency['n']}) |",
        f"| `Pipeline Errors / Missing / Invalid` | `{len(err_rows)} / {len(missing_rows)} / {len(invalid_rows)}` (of `{len(questions)}`) |",
        "",
        "## Failure Buckets",
        f"- `retrieval_miss_at_4`: `{len(buckets['retrieval_miss_at_4'])}` {buckets['retrieval_miss_at_4']}",
        f"- `low_nli_entailment (<70%)`: `{len(buckets['low_nli_entailment'])}` {buckets['low_nli_entailment']}",
        f"- `nli_contradiction (>0%)`: `{len(buckets['nli_contradiction'])}` {buckets['nli_contradiction']}",
        f"- `judge_partial_or_wrong`: `{len(buckets['judge_partial_or_wrong'])}` {buckets['judge_partial_or_wrong']}",
        "",
    ])

    if gate_info:
        rep_lines.extend([
            "## Retrieval Gate Check",
            f"- `passed={gate_info['passed']}` (`len_gt_4={gate_info['len_gt_4_count']}/{gate_info['checked']}`, `prefix_match={gate_info['prefix_match_count']}/{gate_info['checked']}`)",
            "",
        ])

    if s4_rows:
        rep_lines.extend([
            f"## Appendix: RAGAS (`judge={ragas_judge}`, failed/None rows={ragas_failed})",
            "",
            "| RAGAS Metric | Score `[95% CI]` |",
            "|---|---|",
        ])
        for label, key in ragas_metrics:
            rep_lines.append(f"| `{label}` | {_ci_str(ragas_stats[key])} |")

    if baseline_summary_path and Path(baseline_summary_path).exists():
        base_sum = json.loads(Path(baseline_summary_path).read_text(encoding="utf-8"))
        comp_rows = [
            ("Hit@1", ("retrieval", "hit@1")),
            ("Hit@4", ("retrieval", "hit@4")),
            ("Hit@10", ("retrieval", "hit@10")),
            ("MRR@4", ("retrieval", "mrr@4")),
            ("NDCG@4", ("retrieval", "ndcg@4")),
            ("Answer Correctness (Judge)", ("generation", "answer_correctness_judge")),
            ("NLI Entailed (Macro)", ("generation", "nli_entailed")),
            ("NLI Contradicted (Macro)", ("generation", "nli_contradicted")),
            ("NLI Entailed (Micro)", ("generation", "nli_micro_entailed")),
            ("RAGAS Faithfulness", ("overall_ragas", "ragas_faithfulness")),
            ("RAGAS Answer Relevancy", ("overall_ragas", "ragas_answer_relevancy")),
            ("RAGAS Answer Correctness", ("overall_ragas", "ragas_answer_correctness")),
        ]
        rep_lines.extend([
            "",
            f"## Baseline vs. Current Comparison (`baseline={baseline_summary_path}`)",
            "",
            "| Metric | Baseline | Current | Delta |",
            "|---|---:|---:|---:|",
        ])
        for label, (sec, k) in comp_rows:
            bv = (base_sum.get(sec) or {}).get(k)
            cv = (summary.get(sec) or {}).get(k)
            bs = f"{bv * 100:.2f}%" if bv is not None else "N/A"
            cs = f"{cv * 100:.2f}%" if cv is not None else "N/A"
            ds = f"{(cv - bv) * 100:+.2f} pp" if (bv is not None and cv is not None) else "N/A"
            rep_lines.append(f"| `{label}` | {bs} | {cs} | {ds} |")

    if gap_rows:
        rep_lines.extend([
            "",
            "## Appendix: Top-10 `|NLI - RAGAS|` Faithfulness Gaps",
            "",
            "| ID | NLI Entailed | RAGAS Faithfulness | `|Gap|` |",
            "|---|---:|---:|---:|",
        ])
        for gr in gap_rows[:10]:
            rep_lines.append(f"| `{gr['id']}` | {gr['nli_entailed']:.3f} | {gr['ragas_faithfulness']:.3f} | {gr['abs_gap']:.3f} |")

    rep_lines.extend([
        "",
        "## Metric Definitions & Methodology",
        "- **Binary retrieval/refusal metrics** (`Hit@K`, `Precision@1`, `Unanswerable Refusal`, `False Refusal`): scored `{0, 1}` per question with 95% **Wilson score** intervals (`k/n`).",
        "- **Graded/ratio per-question metrics** (`Page/Parent Recall@K`, `MRR@K`, `NDCG@K`, `Answer Correctness Judge` in `{0, 0.5, 1}`, macro `NLI`, `RAGAS`): averaged over `n` evaluated questions with 2,000-resample **Bootstrap** 95% intervals (`seed=42`).",
        "- **Macro vs. Micro NLI**: Macro NLI averages per-question claim fractions equally across `n` evaluated answers; Micro NLI pools all individual claims (`sum / total_claims`) with claim-level Wilson 95% CIs (note: claims within the same answer are clustered).",
        "- **NLI Premise Alignment (`nli-deberta-v3-small`, max_length=512)**: Citations (`[S#]`, dangling `According to [S#],` lead-ins), HTML tags, and markdown wrappers are normalized cleanly; contradiction requires `P(contra) >= 0.90` on the highest token-F1 overlap window without any `max P(entail) >= 0.50`.",
        "",
        "## Limitations",
        "- `llama3.1:latest` (8B) and `nli-deberta-v3-small` can be conservative on dense mathematical notation and table outputs.",
        "- Page-level gold matching (`Page Recall@4`) is lenient when adjacent textbook sections share printed page numbers.",
        f"- Unanswerable evaluation covers `n = {len(unans_valid)}` controls (`rg-10`, `rg-47..rg-50`).",
        "",
    ])
    report_text = "\n".join(rep_lines)
    Path(os.path.join(work_dir, "EVAL_REPORT.md")).write_text(report_text, encoding="utf-8")
    if results_md_path:
        Path(results_md_path).write_text(report_text, encoding="utf-8")
    logger.info("Wrote %s and %s", report_path, os.path.join(work_dir, "EVAL_REPORT.md"))
    return summary


# ---------------------------------------------------------------------------
# Subprocess Orchestrator & CLI
# ---------------------------------------------------------------------------

def _run_subprocess_stage(stage: str, args: argparse.Namespace) -> int:
    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--stage", stage,
        "--testset", args.testset,
        "--seed-records", args.seed_records,
        "--work-dir", args.work_dir,
        "--report", args.report,
        "--k", str(args.k),
        "--batch-size", str(args.batch_size),
        "--timeout", str(args.timeout),
        "--max-workers", str(args.max_workers),
        "--ragas-llm", args.ragas_llm,
    ]
    if args.max_samples is not None:
        cmd.extend(["--max-samples", str(args.max_samples)])
    if args.reuse_gemma_ragas:
        cmd.append("--reuse-gemma-ragas")
    if getattr(args, "fresh_rag", False):
        cmd.append("--fresh-rag")
    if getattr(args, "baseline_summary", None):
        cmd.extend(["--baseline-summary", args.baseline_summary])
    if getattr(args, "results_md", None):
        cmd.extend(["--results-md", args.results_md])

    logger.info("=== Stage: %s ===", stage)
    res = subprocess.run(cmd)
    if res.returncode != 0:
        logger.error("Stage '%s' exited with code %d", stage, res.returncode)
    return res.returncode


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate 50 RAGAS questions cleanly with uncapped IR & calibrated NLI."
    )
    parser.add_argument("--testset", default=DEFAULT_TESTSET)
    parser.add_argument("--seed-records", default=DEFAULT_SEED_RECORDS)
    parser.add_argument("--work-dir", default=DEFAULT_WORK_DIR)
    parser.add_argument("--report", default=DEFAULT_REPORT_PATH)
    parser.add_argument("--k", type=int, default=PROD_K)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=3)
    parser.add_argument("--timeout", type=int, default=300)
    parser.add_argument("--max-workers", type=int, default=1)
    parser.add_argument("--ragas-llm", default=JUDGE_MODEL, help="External Ollama judge model for RAGAS")
    parser.add_argument("--reuse-gemma-ragas", action="store_true", help="Reuse v1 gemma3:4b RAGAS scores")
    parser.add_argument("--skip-ragas", action="store_true", help="Skip Stage 4 RAGAS LLM loop")
    parser.add_argument("--fresh-rag", action="store_true", help="Run Stage 1 RAG and Stage 2 Judge fresh without seed reuse")
    parser.add_argument("--baseline-summary", default=None, help="Optional baseline summary.json for comparison table")
    parser.add_argument("--results-md", default=None, help="Optional path (e.g., RESULTS.md) to write detailed report copy")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument(
        "--stage",
        choices=["all", "rag", "judge", "metrics", "ragas", "report"],
        default="all",
    )

    args = parser.parse_args()
    questions = load_questions(args.testset)
    if args.max_samples is not None:
        questions = questions[: args.max_samples]

    if args.dry_run:
        ans_n = sum(1 for q in questions if q.get("answerable", True))
        seed_n = sum(1 for q in questions if q["id"] in _load_seed_records(args.seed_records))
        print(
            f"\n50-Q Testset ready: {args.testset} "
            f"(N={len(questions)}: {ans_n} answerable, {len(questions) - ans_n} unanswerable, "
            f"{seed_n} reusable cached Stage-1 records)\n"
        )
        return

    if args.force:
        clear_stage_artifacts(args.work_dir, args.stage)

    if args.stage == "all":
        stages = ("rag", "judge", "metrics", "report") if args.skip_ragas else ("rag", "judge", "metrics", "ragas", "report")
        for st in stages:
            rc = _run_subprocess_stage(st, args)
            if rc != 0:
                sys.exit(rc)
        # Generate blind 25-sentence NLI audit file automatically after metrics
        try:
            from scripts.nli_audit import sample_nli_audit
            claims_p = os.path.join(args.work_dir, "stage3_claims.jsonl")
            csv_p = os.path.join(args.work_dir, "nli_audit.csv")
            if Path(claims_p).exists() and not Path(csv_p).exists():
                sample_nli_audit(
                    claims_path=claims_p,
                    csv_path=csv_p,
                    key_path=os.path.join(args.work_dir, "nli_audit_key.json"),
                )
        except Exception as exc:
            logger.warning("Could not sample NLI audit CSV (%s)", exc)
        print(f"\nReport written to {args.report} (detailed report: {os.path.join(args.work_dir, 'EVAL_REPORT.md')})")
        return

    os.makedirs(args.work_dir, exist_ok=True)
    if args.stage == "rag":
        seed_rec = "" if args.fresh_rag else args.seed_records
        run_stage1_rag(questions, work_dir=args.work_dir, seed_records_path=seed_rec, k=args.k)
    elif args.stage == "judge":
        seed_jdg = "" if args.fresh_rag else DEFAULT_SEED_JUDGMENTS
        run_stage2_judge(questions, work_dir=args.work_dir, seed_judgments_path=seed_jdg)
    elif args.stage == "metrics":
        run_stage3_metrics(questions, work_dir=args.work_dir)
    elif args.stage == "ragas":
        run_stage4_ragas(
            questions, work_dir=args.work_dir, batch_size=args.batch_size,
            timeout=args.timeout, max_workers=args.max_workers,
            ragas_llm=args.ragas_llm, reuse_gemma_ragas=args.reuse_gemma_ragas,
        )
    elif args.stage == "report":
        generate_fr_markdown(
            questions,
            work_dir=args.work_dir,
            report_path=args.report,
            testset_path=args.testset,
            baseline_summary_path=args.baseline_summary,
            results_md_path=args.results_md,
        )


if __name__ == "__main__":
    main()
