"""
scripts/run_eval.py — Isolated multi-set evaluator for v2-fixes (Steps 0-9).

Runs RAG answering, optional/cached closed-book baseline, LLM correctness judging,
and eval_rag.score() into an explicit --work-dir (never modifying root results.json
or frozen v1 files), on an explicit --sets subset (e.g., --sets dev dev2).
"""
from __future__ import annotations

import os

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import argparse
import gc
import json
import sys
import time
import urllib.request
from pathlib import Path

import ollama

_repo_root = Path(__file__).resolve().parent.parent
if str(_repo_root) not in sys.path:
    sys.path.insert(0, str(_repo_root))

import eval_rag as E

CLOSED_CACHE_PATH = Path("evaluation/results/closed_book_cache.jsonl")
DEV2_FAST_PATH = Path("evaluation/testdata/dev_fast_ids.json")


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


def load_selected_sets(sets: list[str]) -> list[dict]:
    """Load canonical benchmark rows preserving global deterministic IDs across sets."""
    want_fast = "dev2_fast" in sets
    base_sets = [s for s in sets if s != "dev2_fast"]
    if want_fast and "dev2" not in base_sets:
        base_sets.append("dev2")

    rows = E.load_testset(
        testset_path="evaluation/testdata/dev_legacy.jsonl",
        handwritten_path="evaluation/testdata/unanswerable_stress.jsonl",
        v2_path="evaluation/testdata/independent_benchmark.jsonl",
        dev2_path="evaluation/testdata/dev_tuning.jsonl",
        holdout_path="evaluation/testdata/blind_holdout.jsonl",
        sets=base_sets,
    )
    if want_fast and "dev2" not in sets:
        if not DEV2_FAST_PATH.exists():
            raise FileNotFoundError(f"Missing stratified dev2_fast subset file: {DEV2_FAST_PATH}")
        fast_ids = set(json.loads(DEV2_FAST_PATH.read_text(encoding="utf-8"))["ids"])
        rows = [r for r in rows if not (r.get("src") == "dev2" and r.get("id") not in fast_ids)]
    return rows


def _read_cache_by_id(path: Path) -> dict[str, dict]:
    if not path.exists():
        return {}
    out = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            out[r["id"]] = r
    return out


def run_answers_isolated(
    tests: list[dict],
    work_dir: Path,
    seed: int,
    with_closed_book: bool,
    reuse_closed_book: bool,
) -> None:
    ans_path = work_dir / "answers.jsonl"
    existing = E.read_jsonl(str(ans_path)) if ans_path.exists() else []
    if existing:
        E.validate_unique_ids(existing, str(ans_path))
    done = {r["id"] for r in existing}
    todo = [r for r in tests if r["id"] not in done]

    cb_cache = _read_cache_by_id(CLOSED_CACHE_PATH) if reuse_closed_book else {}
    print(f"[answer] dir={work_dir} total={len(tests)} already_done={len(done)} todo={len(todo)}", flush=True)

    from src.rag.config import load_config
    cfg_raw = load_config().raw
    num_ctx = int(cfg_raw.get("NUM_CTX", 8192))

    # Pass 1: RAG answers only (keep Ollama pinned at NUM_CTX to avoid runner reload thrash)
    if todo:
        try:
            ollama.chat(
                model=E.RAG_LLM,
                messages=[{"role": "user", "content": "ok"}],
                options={"temperature": 0, "seed": seed, "num_ctx": num_ctx},
            )
        except Exception:
            pass

        for i, r in enumerate(todo, 1):
            gc.collect()
            t0 = time.time()
            ans_text, ctxs, status, err = E._answer_with_status(r["q"], max_retries=2)
            lat = time.time() - t0
            retrieved_rows = [{"parent_id": c["parent_id"], "pages": c["pages"]} for c in E.retrieve(r["q"], max(E.KS))]
            is_ans_row = bool(r.get("answerable", r.get("type") != "unanswerable"))
            cb_text = cb_cache[r["id"]].get("closed_book") if (with_closed_book and is_ans_row and r["id"] in cb_cache) else None

            row = {
                "id": r["id"],
                "src": r["src"],
                "answerable": is_ans_row,
                "status": status,
                "error": err,
                "answer": ans_text,
                "contexts": ctxs,
                "latency": lat,
                "retrieved": retrieved_rows,
                "closed_book": cb_text,
            }
            E.append_jsonl(str(ans_path), row)
            if i % 10 == 0 or i == len(todo):
                print(f"  [answer] {i}/{len(todo)} ({r['src']}:{r['id']}, {lat:.1f}s)", flush=True)

    # Pass 2: batched closed-book fill/generation (at most 1 context-size switch total)
    if with_closed_book:
        all_rows = E.read_jsonl(str(ans_path))
        test_by_id = {r["id"]: r for r in tests}
        need_cb = [row for row in all_rows if row.get("answerable") and not row.get("closed_book")]
        updated = False
        new_cb_records = []
        for row in all_rows:
            if row.get("answerable") and not row.get("closed_book"):
                rid = row["id"]
                if rid in cb_cache and "closed_book" in cb_cache[rid]:
                    row["closed_book"] = cb_cache[rid]["closed_book"]
                    updated = True
        remaining = [row for row in all_rows if row.get("answerable") and not row.get("closed_book")]
        if remaining:
            print(f"[closed_book] generating {len(remaining)} uncached closed-book answers...", flush=True)
            existing_cb = _read_cache_by_id(CLOSED_CACHE_PATH)
            for idx, row in enumerate(remaining, 1):
                q_txt = test_by_id[row["id"]]["q"]
                try:
                    cb_resp = ollama.chat(
                        model=E.RAG_LLM,
                        messages=[{"role": "user", "content": q_txt}],
                        options={"temperature": 0, "seed": seed, "num_ctx": 1024, "num_predict": 180},
                    )
                    cb_text = cb_resp["message"]["content"].strip()
                    row["closed_book"] = cb_text
                    cur = existing_cb.get(row["id"], {"id": row["id"]})
                    cur["closed_book"] = cb_text
                    existing_cb[row["id"]] = cur
                    updated = True
                except Exception as exc:
                    print(f"  [warn] closed_book failed for {row['id']}: {exc}", flush=True)
                if idx % 5 == 0 or idx == len(remaining):
                    if updated:
                        ans_path.write_text(
                            "\n".join(json.dumps(r, ensure_ascii=False) for r in all_rows) + "\n",
                            encoding="utf-8",
                        )
                        CLOSED_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
                        CLOSED_CACHE_PATH.write_text(
                            "\n".join(json.dumps(v, ensure_ascii=False) for v in existing_cb.values()) + "\n",
                            encoding="utf-8",
                        )
                    print(f"  [closed_book] {idx}/{len(remaining)}", flush=True)
        if updated:
            ans_path.write_text(
                "\n".join(json.dumps(r, ensure_ascii=False) for r in all_rows) + "\n",
                encoding="utf-8",
            )


def run_judge_isolated(
    tests: list[dict],
    work_dir: Path,
    judge_model: str,
    seed: int,
    reuse_closed_book: bool,
) -> None:
    ans_path = work_dir / "answers.jsonl"
    jd_path = work_dir / "judgments.jsonl"
    answers = E.validate_unique_ids(E.read_jsonl(str(ans_path)), str(ans_path))
    test_map = {r["id"]: r for r in tests}
    done = {(j["id"], j["which"]) for j in E.read_jsonl(str(jd_path))} if jd_path.exists() else set()
    cb_cache = _read_cache_by_id(CLOSED_CACHE_PATH) if reuse_closed_book else {}

    # Unload generator model so judge model gets clean VRAM allocation
    _unload_ollama(E.RAG_LLM)
    gc.collect()

    todo_count = 0
    new_cb_judgments = []
    for a in answers:
        r = test_map.get(a["id"])
        if not r:
            continue
        is_ans = bool(r.get("answerable", r.get("type") != "unanswerable"))
        if not is_ans:
            continue

        # RAG judgment
        if (a["id"], "rag") not in done:
            cand = E.clean_answer_for_nli(a.get("answer") or "")
            if a.get("status") != "success" or not cand.strip():
                j_row = {"id": a["id"], "which": "rag", "score": 0, "reason": "Empty or errored RAG output."}
            else:
                prompt = E.JUDGE_PROMPT.format(q=r["q"], ref=r["ref"], a=cand)
                out = _judge_json(prompt, judge_model, seed)
                s = max(0, min(2, int(out.get("score", 0)))) if out else 0
                reason = str((out or {}).get("reason", ""))
                j_row = {"id": a["id"], "which": "rag", "score": s, "reason": reason}
            E.append_jsonl(str(jd_path), j_row)
            done.add((a["id"], "rag"))
            todo_count += 1
            if todo_count % 15 == 0:
                print(f"  [judge] completed {todo_count} new judgments...", flush=True)

        # Closed-book judgment (reuse cache if present and closed_book text exists)
        if a.get("closed_book") and (a["id"], "closed_book") not in done:
            cached_cb = cb_cache.get(a["id"], {})
            if "cb_judge_score" in cached_cb and cached_cb.get("judge_model") == judge_model:
                j_row = {
                    "id": a["id"],
                    "which": "closed_book",
                    "score": int(cached_cb["cb_judge_score"]),
                    "reason": cached_cb.get("cb_judge_reason", ""),
                }
            else:
                prompt = E.JUDGE_PROMPT.format(q=r["q"], ref=r["ref"], a=a["closed_book"])
                out = _judge_json(prompt, judge_model, seed)
                s = max(0, min(2, int(out.get("score", 0)))) if out else 0
                reason = str((out or {}).get("reason", ""))
                j_row = {"id": a["id"], "which": "closed_book", "score": s, "reason": reason}
                new_cb_judgments.append({"id": a["id"], "cb_judge_score": s, "cb_judge_reason": reason, "judge_model": judge_model})
            E.append_jsonl(str(jd_path), j_row)
            done.add((a["id"], "closed_book"))

    if new_cb_judgments:
        CLOSED_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
        existing_cb = _read_cache_by_id(CLOSED_CACHE_PATH)
        for rec in new_cb_judgments:
            cur = existing_cb.get(rec["id"], {"id": rec["id"]})
            cur.update(rec)
            existing_cb[rec["id"]] = cur
        CLOSED_CACHE_PATH.write_text(
            "\n".join(json.dumps(v, ensure_ascii=False) for v in existing_cb.values()) + "\n",
            encoding="utf-8",
        )
    print(f"[judge] done (new_calls={todo_count}, total_judgments={len(done)})", flush=True)


def _judge_json(prompt: str, model: str, seed: int, retries: int = 3) -> dict | None:
    for attempt in range(retries):
        try:
            resp = ollama.chat(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                format="json",
                options={"temperature": 0 if attempt == 0 else 0.2, "seed": seed + attempt * 100, "num_ctx": 2048, "num_predict": 100},
            )
            return json.loads(resp["message"]["content"].strip())
        except Exception:
            time.sleep(0.3)
    return None


def print_summary(work_dir: Path) -> None:
    res = json.loads((work_dir / "results.json").read_text(encoding="utf-8"))
    nli_note = " [NLI skipped]" if res.get("nli_skipped") else ""
    print(f"\n=== SUMMARY ({work_dir}){nli_note} ===")
    for src_key in sorted(res.get("sources", {})):
        meta = res["sources"][src_key]
        lat = meta.get("latency_s", {})
        micro = meta.get("nli_micro", {})
        sc = meta.get("status_counts", {})
        base = res.get(f"src:{src_key}", {})
        ans_tbl = res.get(f"src:{src_key}:answerable", base)
        un_tbl = res.get(f"src:{src_key}:unanswerable")

        def _fmt(tbl, k):
            v = (tbl or {}).get(k)
            if not isinstance(v, dict) or v.get("mean") is None:
                return "-"
            ci = v.get("ci95")
            ci_str = f" [{ci[0]:.3f},{ci[1]:.3f}]" if isinstance(ci, (list, tuple)) and len(ci) == 2 else ""
            return f"{v['mean']:.3f}{ci_str} (n={v['n']})"

        micro_er = micro.get("entailed_rate") or {}
        micro_ent = micro_er.get("mean")
        micro_ci = micro_er.get("ci95")
        micro_ci_str = (
            f" [{micro_ci[0]:.3f},{micro_ci[1]:.3f}]"
            if isinstance(micro_ci, (list, tuple)) and len(micro_ci) == 2
            else ""
        )
        micro_str = (
            f"{micro_ent:.4f}{micro_ci_str} ({micro.get('entailed')}/{micro.get('n_claims')})"
            if micro_ent is not None
            else "-"
        )
        print(
            f"[{src_key}] n={meta['n']} (ans={meta['answerable_n']}, unans={meta['unanswerable_n']}) "
            f"status={sc} lat_p50={lat.get('p50')}s p95={lat.get('p95')}s"
        )
        print(
            f"  Ans : Hit@1={_fmt(ans_tbl,'hit@1')} Hit@3={_fmt(ans_tbl,'hit@3')} Hit@5={_fmt(ans_tbl,'hit@5')} "
            f"MRR={_fmt(ans_tbl,'mrr@10')} Corr={_fmt(ans_tbl,'correctness_judge')} CB={_fmt(ans_tbl,'closed_book_correctness')} "
            f"Gain={_fmt(ans_tbl,'rag_gain_over_closed_book')} FalseRef={_fmt(ans_tbl,'false_refusal_rate')}"
        )
        print(
            f"  NLI : macro_ent={_fmt(ans_tbl,'faithfulness_nli')} sent+short={_fmt(ans_tbl,'faithfulness_nli_sent_plus_short')} "
            f"micro_ent={micro_str}"
        )
        if un_tbl is not None:
            print(f"  Unans: RefuseRecall={_fmt(un_tbl,'unanswerable_refusal_rate')} ({_fmt(base,'unanswerable_refusal_rate')})")
        xref = res.get(f"src:{src_key}:type:crossref")
        if xref:
            print(f"  Xref: Hit@1={_fmt(xref,'hit@1')} Hit@5={_fmt(xref,'hit@5')} Corr={_fmt(xref,'correctness_judge')}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", nargs="+", default=["dev2_fast"],
                    choices=["dev", "dev2", "dev2_fast", "handwritten", "v2_independent", "holdout_v3"])
    ap.add_argument("--work-dir", required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--judge-model", default=E.EVAL_MODEL)
    ap.add_argument("--with-closed-book", action="store_true")
    ap.add_argument("--no-closed-book-cache", action="store_true")
    ap.add_argument("--score-only", action="store_true")
    ap.add_argument("--skip-nli", action="store_true", help="Skip slow CPU NLI scoring (use full NLI at Steps 7 and 9)")
    args = ap.parse_args()

    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    tests = load_selected_sets(args.sets)
    (work_dir / "testset.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in tests) + "\n",
        encoding="utf-8",
    )

    if not args.score_only:
        run_answers_isolated(
            tests=tests,
            work_dir=work_dir,
            seed=args.seed,
            with_closed_book=args.with_closed_book or (not args.no_closed_book_cache and CLOSED_CACHE_PATH.exists()),
            reuse_closed_book=not args.no_closed_book_cache,
        )
        run_judge_isolated(
            tests=tests,
            work_dir=work_dir,
            judge_model=args.judge_model,
            seed=args.seed,
            reuse_closed_book=not args.no_closed_book_cache,
        )

    # Ensure Ollama VRAM is released before CPU/CUDA NLI scoring loads CrossEncoder.
    _unload_ollama(args.judge_model)
    _unload_ollama(E.RAG_LLM)
    gc.collect()

    E.score(work_dir=str(work_dir), strict_ids=True, skip_nli=args.skip_nli)
    print_summary(work_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
