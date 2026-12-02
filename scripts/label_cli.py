"""
scripts/label_cli.py — Interactive blind terminal labeler for human_check.csv and nli_audit.csv.

Reads ONLY the blind CSV (never touches *_key.json), displays one item cleanly at a time,
writes every label immediately after entry, and resumes on the next unlabeled row.

Usage:
    python scripts/label_cli.py human   # grade 20 answers (0 / 1 / 2) in human_check.csv
    python scripts/label_cli.py nli     # verify 25 claims (s / n / c) in nli_audit.csv
"""
from __future__ import annotations

import argparse
import csv
import shutil
import textwrap
from collections import Counter
from pathlib import Path
from typing import Dict, List


NLI_INPUT_MAP = {
    "s": "supported",
    "supported": "supported",
    "entailed": "supported",
    "n": "neutral",
    "neutral": "neutral",
    "unsupported": "neutral",
    "c": "contradicted",
    "contradicted": "contradicted",
    "contradiction": "contradicted",
}


def _wrap_block(label: str, text: str, width: int) -> None:
    print(f"\n{label}:")
    raw = (text or "").strip()
    if not raw:
        print("  (empty)")
        return
    for para in raw.splitlines():
        para = para.strip()
        if not para:
            print()
            continue
        print(
            textwrap.fill(
                para,
                width=width,
                initial_indent="  ",
                subsequent_indent="  ",
                break_long_words=False,
                break_on_hyphens=False,
            )
        )


def _save_csv(path: Path, fieldnames: List[str], rows: List[Dict[str, str]]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _run_interactive(csv_path: Path, mode: str) -> int:
    if not csv_path.exists():
        print(f"File not found yet: {csv_path}")
        if mode == "nli":
            print("Wait for `eval_rag.py score` + `scripts/nli_audit.py sample` to finish first.")
        return 1

    with open(csv_path, "r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        fieldnames = list(reader.fieldnames or [])
        rows = list(reader)

    if not rows or "human" not in fieldnames:
        print(f"Invalid or empty CSV: {csv_path}")
        return 1

    total = len(rows)
    unlabeled = [i for i, r in enumerate(rows) if not (r.get("human") or "").strip()]
    if not unlabeled:
        counts = Counter((r.get("human") or "").strip() for r in rows)
        print(f"All {total}/{total} rows in {csv_path} are already labeled: {dict(sorted(counts.items()))}")
        ans = input("Re-review from row 1? [y/N]: ").strip().lower()
        if ans != "y":
            return 0
        idx = 0
    else:
        idx = unlabeled[0]

    width = max(64, min(shutil.get_terminal_size((96, 24)).columns - 4, 100))

    while 0 <= idx < total:
        row = rows[idx]
        done_n = sum(1 for r in rows if (r.get("human") or "").strip())
        cur_val = (row.get("human") or "").strip()
        cur_tag = f" [current={cur_val}]" if cur_val else ""

        print("\n" + "=" * min(width + 2, 88))
        if mode == "human":
            print(f"[{idx + 1}/{total}] id={row.get('id', '')}{cur_tag}   (labeled so far: {done_n}/{total})")
            print("-" * min(width + 2, 88))
            _wrap_block("QUESTION", row.get("question", ""), width)
            _wrap_block("REFERENCE (ground truth)", row.get("reference", ""), width)
            _wrap_block("CANDIDATE ANSWER", row.get("answer", ""), width)
            print("-" * min(width + 2, 88))
            print("Rubric: 2 = key fact(s) present & nothing contradictory | 1 = partial | 0 = wrong / contradicts / missing")
            prompt = "Type 0, 1, or 2  (b=back, k=skip, q=quit): "
        else:
            print(
                f"[{idx + 1}/{total}] claim_id={row.get('claim_id', '')} (qid={row.get('question_id', '')})"
                f"{cur_tag}   (labeled so far: {done_n}/{total})"
            )
            print("-" * min(width + 2, 88))
            _wrap_block("QUESTION", row.get("question", ""), width)
            _wrap_block("CLAIM SENTENCE", row.get("sentence", ""), width)
            _wrap_block("BEST CONTEXT WINDOW", row.get("best_context_window", ""), width)
            print("-" * min(width + 2, 88))
            print("Verdict: s = supported | n = neutral (not entailed/not clearly contradicted) | c = contradicted")
            prompt = "Type s, n, or c  (b=back, k=skip, q=quit): "

        try:
            raw = input(prompt).strip().lower()
        except (EOFError, KeyboardInterrupt):
            print("\nSaved and paused cleanly.")
            return 0

        if raw == "q":
            print(f"Saved progress -> {csv_path}")
            return 0
        if raw == "b":
            idx = max(0, idx - 1)
            continue
        if raw == "k":
            idx += 1
            continue

        if mode == "human":
            if raw not in {"0", "1", "2"}:
                print("  Invalid input. Enter 0, 1, or 2 (or b/k/q).")
                continue
            label = raw
        else:
            if raw not in NLI_INPUT_MAP:
                print("  Invalid input. Enter s (supported), n (neutral), or c (contradicted) (or b/k/q).")
                continue
            label = NLI_INPUT_MAP[raw]

        row["human"] = label
        _save_csv(csv_path, fieldnames, rows)
        print(f"  -> saved '{label}' for row {idx + 1}/{total}")

        next_unlabeled = next((j for j in range(idx + 1, total) if not (rows[j].get("human") or "").strip()), None)
        idx = next_unlabeled if next_unlabeled is not None else idx + 1

    counts = Counter((r.get("human") or "").strip() for r in rows)
    print("\n" + "=" * 60)
    print(f"Completed labeling {sum(counts.values())}/{total} rows in {csv_path}!")
    print(f"Label counts: {dict(sorted(counts.items()))}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Interactive terminal labeler for blind evaluation CSVs.")
    ap.add_argument("mode", choices=["human", "nli"])
    ap.add_argument("--eval-dir", default=".", help="Directory containing human_check.csv / nli_audit.csv")
    ap.add_argument("--csv", default="", help="Optional path override to CSV")
    args = ap.parse_args()
    default_name = "human_check.csv" if args.mode == "human" else "nli_audit.csv"
    csv_path = Path(args.csv) if args.csv else (Path(args.eval_dir) / default_name)
    return _run_interactive(csv_path, args.mode)


if __name__ == "__main__":
    raise SystemExit(main())
