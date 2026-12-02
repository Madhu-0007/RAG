"""
scripts/freeze_check.py - Step 4 Freeze & Retrieval Gate Verification.

Records:
  - git rev-parse HEAD and working tree status
  - `ollama list` and `ollama show` for installed models (gemma3:4b, llama3.1:latest, etc.)
  - Frozen config.yaml decoding and retrieval settings
  - Gate check on 5 questions:
      1) eval_rag.retrieve(q, 4) parent_ids vs RAGPipeline(load_config()).query(q) source parent_ids
      2) len(eval_rag.retrieve(q, 10)) > 4 for >= 3/5 questions

Writes data/eval_history/FREEZE.md and exits cleanly (printing exact PASS/FAIL gate status).
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import gc
import json
import subprocess
import sys
import urllib.request
from pathlib import Path

_repo_root = Path(__file__).resolve().parent.parent
if str(_repo_root) not in sys.path:
    sys.path.insert(0, str(_repo_root))

OUT_FREEZE = Path("evaluation/results/freeze_check.md")
TESTSET = Path("evaluation/testdata/regression_50.jsonl")


def _run_text(cmd: list[str]) -> str:
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        out = (res.stdout or "").strip()
        err = (res.stderr or "").strip()
        return out or err or f"(exit {res.returncode})"
    except Exception as exc:
        return f"(error: {exc})"


def _unload_ollama(model: str, host: str = "http://localhost:11434") -> None:
    try:
        req = urllib.request.Request(
            host.rstrip("/") + "/api/generate",
            data=json.dumps({"model": model, "keep_alive": 0}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=10) as resp:
            resp.read()
    except Exception:
        pass


def main() -> int:
    try:
        import torch
        torch.set_num_threads(1)
    except Exception:
        pass

    import eval_rag
    from src.rag.config import load_config
    from src.rag.pipeline import RAGPipeline

    git_head = _run_text(["git", "rev-parse", "HEAD"])
    git_status = _run_text(["git", "status", "--short"]) or "(clean)"
    ollama_list = _run_text(["ollama", "list"])

    # Capture exact SHA256 model digests from Ollama /api/tags
    cfg_pre = load_config()
    host_pre = (cfg_pre.raw if hasattr(cfg_pre, "raw") else cfg_pre).get("OLLAMA_HOST", "http://localhost:11434")
    ollama_digests = {}
    try:
        with urllib.request.urlopen(host_pre.rstrip("/") + "/api/tags", timeout=10) as resp:
            tags_data = json.loads(resp.read().decode("utf-8"))
            for m in tags_data.get("models", []):
                ollama_digests[m.get("name")] = m.get("digest")
    except Exception as exc:
        ollama_digests["error"] = str(exc)

    models_to_show = []
    for line in ollama_list.splitlines()[1:]:
        parts = line.split()
        if parts:
            models_to_show.append(parts[0])
    if not models_to_show:
        models_to_show = ["gemma3:4b", "llama3.1:latest"]

    ollama_shows = {m: _run_text(["ollama", "show", m]) for m in models_to_show}

    cfg = load_config()
    raw = cfg.raw if hasattr(cfg, "raw") else cfg
    frozen_keys = [
        "PATHS",
        "LLM_MODEL", "OLLAMA_HOST", "NUM_CTX", "TEMPERATURE", "SEED",
        "EMBEDDING_MODEL", "QUERY_INSTRUCTION", "QUERY_INSTRUCTION_ONLY_FOR_QUERIES",
        "RETRIEVAL_MODE", "TOP_K", "CANDIDATE_POOL_SIZE", "MAX_PARENTS",
        "MAX_CONTEXT_WORDS", "CONTEXT_ORDER", "BM25_WEIGHT", "DENSE_WEIGHT",
        "BM25_ALLOW_MATH_SYMBOLS", "RRF_K", "LABEL_MATCH_BOOST", "SECTION_EXAMPLE_BOOST",
        "RERANKER_ENABLED", "RERANKER_MODEL", "RERANKER_WEIGHT", "RERANKER_CE_RRF_K",
        "RERANKER_TOP_PARENTS", "RERANKER_WINDOW_CHARS", "RERANKER_WINDOW_STRIDE",
        "RERANKER_MAX_WINDOWS_PER_PARENT", "RERANKER_WINDOW_TOP_CANDIDATES",
        "RERANKER_MAX_LENGTH", "RERANKER_INCLUDE_TABLES",
        "QUERY_DECOMPOSITION_ENABLED",
        "ABSTENTION_GATE_ENABLED", "ABSTENTION_CE_MAX_THRESHOLD",
        "ABSTENTION_COV_IDF_THRESHOLD", "ABSTENTION_DENSE_THRESHOLD",
        "ABSTENTION_SKIP_WHEN_LABEL_MATCH",
        "VERIFIER_ENABLED", "VERIFIER_MAX_REPAIRS",
    ]
    frozen_cfg = {k: raw.get(k) for k in frozen_keys if k in raw}

    # Pick first 5 answerable questions from data/ragas_testset.jsonl
    qs = [
        json.loads(line)
        for line in TESTSET.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    sample_qs = [q for q in qs if q.get("answerable", True)][:5]

    pipeline = RAGPipeline(cfg)
    prev_pipeline, prev_retriever = eval_rag._pipeline, eval_rag._retriever
    eval_rag._pipeline = pipeline
    eval_rag._retriever = pipeline.retriever
    gate_rows = []
    try:
        for q in sample_qs:
            gc.collect()
            qid = q["id"]
            qtext = q["q"]

            r4 = eval_rag.retrieve(qtext, k=4)
            r10 = eval_rag.retrieve(qtext, k=10)
            pres = pipeline.query(qtext)

            r4_ids = [x["parent_id"] for x in r4]
            r10_ids = [x["parent_id"] for x in r10]
            src_ids = [s.get("parent_id") for s in (pres.get("sources") or [])]

            exact_k4_eq_src = (r4_ids == src_ids)
            k4_prefix_of_src = (r4_ids == src_ids[:4])
            src_subset_prefix_of_r10 = (src_ids == r10_ids[:len(src_ids)])
            gt_4 = (len(r10_ids) > 4)

            gate_rows.append({
                "id": qid,
                "status": pres.get("status"),
                "r4_ids": r4_ids,
                "src_ids": src_ids,
                "len_r10": len(r10_ids),
                "exact_k4_eq_src": exact_k4_eq_src,
                "k4_prefix_of_src": k4_prefix_of_src,
                "src_matches_r10_prefix": src_subset_prefix_of_r10,
                "len_r10_gt_4": gt_4,
            })
            print(
                f"[{qid}] exact(r4==src)={exact_k4_eq_src} | r4==src[:4]={k4_prefix_of_src} | "
                f"src==r10[:{len(src_ids)}]={src_subset_prefix_of_r10} | len(r10)={len(r10_ids)} | "
                f"r4={r4_ids} | src={src_ids}"
            )
    finally:
        eval_rag._pipeline = prev_pipeline
        eval_rag._retriever = prev_retriever
        _unload_ollama(raw.get("LLM_MODEL", "gemma3:4b"), host=raw.get("OLLAMA_HOST", "http://localhost:11434"))
        del pipeline
        gc.collect()

    exact_pass_cnt = sum(1 for r in gate_rows if r["exact_k4_eq_src"])
    prefix4_pass_cnt = sum(1 for r in gate_rows if r["k4_prefix_of_src"])
    src_r10_pass_cnt = sum(1 for r in gate_rows if r["src_matches_r10_prefix"])
    gt4_cnt = sum(1 for r in gate_rows if r["len_r10_gt_4"])

    strict_gate_passed = (exact_pass_cnt == 5) and (gt4_cnt >= 3)
    top5_aligned = (src_r10_pass_cnt == 5) and (prefix4_pass_cnt == 5) and (gt4_cnt >= 3)

    lines = [
        "# TextbookRAG — Frozen State & Step 4 Gate Check",
        "",
        f"- **Git HEAD:** `{git_head}`",
        f"- **Git status before freeze:** `{git_status}`",
        f"- **Configured `TOP_K` / `MAX_PARENTS`:** `{raw.get('TOP_K')}` / `{raw.get('MAX_PARENTS')}`",
        f"- **Decoding settings:** `TEMPERATURE = {raw.get('TEMPERATURE')}`, `SEED = {raw.get('SEED')}`, `NUM_CTX = {raw.get('NUM_CTX')}`",
        f"- **Evaluator models:** Judge = `{eval_rag.EVAL_MODEL}` (`temperature=0, seed=42`), NLI = `{eval_rag.NLI_MODEL}`",
        "",
        "## Installed Ollama Models (`ollama list` + digests)",
        "```",
        ollama_list,
        "```",
        "",
        "### Model SHA256 Digests (`/api/tags`)",
        "```json",
        json.dumps(ollama_digests, indent=2),
        "```",
        "",
        "## Model Details (`ollama show`)",
    ]
    for m, txt in ollama_shows.items():
        lines.extend([f"### `{m}`", "```", txt, "```", ""])

    lines.extend([
        "## Frozen Config Settings (`config.yaml`)",
        "```json",
        json.dumps(frozen_cfg, indent=2, ensure_ascii=False),
        "```",
        "",
        "## Step 4 Retrieval Gate Verification (`rg-01`..`rg-05`)",
        f"- **Strict check (`retrieve(q,4) == pipeline sources` for 5/5):** `{exact_pass_cnt}/5`",
        f"- **Top-4 prefix check (`retrieve(q,4) == pipeline sources[:4]` for 5/5):** `{prefix4_pass_cnt}/5`",
        f"- **Production `TOP_K` alignment (`pipeline sources == retrieve(q,10)[:len(sources)]`):** `{src_r10_pass_cnt}/5`",
        f"- **`len(retrieve(q,10)) > 4`:** `{gt4_cnt}/5` (threshold `>= 3/5`)",
        f"- **Strict Gate Passed:** `{strict_gate_passed}`",
        f"- **Production-TOP_K Alignment Passed:** `{top5_aligned}`",
        "",
        "| ID | `len(r10)` | `r4 == src` | `r4 == src[:4]` | `src == r10[:k]` | `retrieve(q,4)` IDs | `pipeline.sources` IDs |",
        "|---|---:|:---:|:---:|:---:|---|---|",
    ])
    for r in gate_rows:
        lines.append(
            f"| `{r['id']}` | {r['len_r10']} | {r['exact_k4_eq_src']} | {r['k4_prefix_of_src']} | "
            f"{r['src_matches_r10_prefix']} | `{r['r4_ids']}` | `{r['src_ids']}` |"
        )
    lines.append("")

    OUT_FREEZE.parent.mkdir(parents=True, exist_ok=True)
    OUT_FREEZE.write_text("\n".join(lines), encoding="utf-8")

    print("\n=== GATE SUMMARY ===")
    print(f"Strict GATE (retrieve(q,4) == pipeline sources, 5/5 & len>4 >=3/5): {strict_gate_passed} ({exact_pass_cnt}/5 exact, {gt4_cnt}/5 len>4)")
    print(f"Top-4 prefix + uncapped r10 alignment: {top5_aligned} ({prefix4_pass_cnt}/5 prefix4, {src_r10_pass_cnt}/5 src==r10[:k])")
    print(f"Wrote: {OUT_FREEZE}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
