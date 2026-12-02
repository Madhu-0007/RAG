"""
scripts/compare_evals.py — CLI comparator for two isolated evaluation directories.

Aligns `per_question.jsonl` strictly by `(src, id)` per source (never pooling across sources)
and `:answerable`/`:unanswerable`, printing paired bootstrap CIs, smoothed two-sided p-values,
exact McNemar tests for binary 0/1 metrics, and cluster-paired bootstrap micro NLI rates.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.rag.evaluation.retrieval_metrics import compare_eval_dirs


def _fmt_num(val: Optional[float], digits: int = 4) -> str:
    if val is None:
        return "-"
    return f"{val:.{digits}f}"


def _fmt_delta(val: Optional[float], digits: int = 4) -> str:
    if val is None:
        return "-"
    return f"{val:+.{digits}f}"


def format_comparison_report(report: Dict[str, Any]) -> str:
    """Render a human-readable per-source comparison table from compare_eval_dirs output."""
    lines: List[str] = [
        f"Comparison: {report['dir_a']} (A) vs {report['dir_b']} (B)",
        f"B={report['B']}  seed={report['seed']}  mode={report['reporting_mode']}",
    ]

    comparisons = report.get("comparisons", {})
    if not comparisons:
        lines.append("No matching source slices found.")
        return "\n".join(lines)

    for slice_name, slice_data in comparisons.items():
        lines.append("")
        lines.append(
            f"=== {slice_name} (n_a={slice_data['n_a']}, n_b={slice_data['n_b']}, "
            f"n_paired={slice_data['n_paired']}, only_in_a={len(slice_data['only_in_a'])}, "
            f"only_in_b={len(slice_data['only_in_b'])}) ==="
        )
        if slice_data["only_in_a"]:
            lines.append(f"  only_in_a: {slice_data['only_in_a']}")
        if slice_data["only_in_b"]:
            lines.append(f"  only_in_b: {slice_data['only_in_b']}")

        metrics = slice_data.get("metrics", {})
        if metrics:
            lines.append(
                f"  {'metric':30s} {'n':>4s} {'mean_a':>8s} {'mean_b':>8s} "
                f"{'delta':>9s} {'ci95_delta':>19s} {'p_boot':>8s} {'n01/n10':>9s} {'mcnemar_p':>10s}"
            )
            for m_name, m in metrics.items():
                ci = m.get("ci95_delta")
                ci_str = f"[{ci[0]:+.4f}, {ci[1]:+.4f}]" if ci else "-"
                disc_str = (
                    f"{m['n01']}/{m['n10']}"
                    if "n01" in m and "n10" in m
                    else "-"
                )
                mc_str = _fmt_num(m.get("mcnemar_p"), 4)
                lines.append(
                    f"  {m_name:30s} {m['n_paired']:4d} {_fmt_num(m.get('mean_a')):>8s} "
                    f"{_fmt_num(m.get('mean_b')):>8s} {_fmt_delta(m.get('delta')):>9s} "
                    f"{ci_str:>19s} {_fmt_num(m.get('p_value')):>8s} "
                    f"{disc_str:>9s} {mc_str:>10s}"
                )

        nli_micro = slice_data.get("nli_micro")
        if nli_micro and nli_micro.get("n_paired", 0) > 0:
            lines.append(
                f"  [nli_micro cluster-paired] n_paired={nli_micro['n_paired']} "
                f"(claims_a={nli_micro['claims_a']}, claims_b={nli_micro['claims_b']})"
            )
            for rate_key in ("entailed_rate", "neutral_rate", "contradicted_rate"):
                r = nli_micro.get(rate_key)
                if not r:
                    continue
                ci = r["ci95_delta"]
                ci_str = f"[{ci[0]:+.4f}, {ci[1]:+.4f}]"
                lines.append(
                    f"    {rate_key:28s} {r['n_paired']:4d} {r['mean_a']:8.4f} "
                    f"{r['mean_b']:8.4f} {r['delta']:+9.4f} {ci_str:>19s} {r['p_value']:8.4f}"
                )

    return "\n".join(lines)


def main(argv: Optional[List[str]] = None) -> int:
    """CLI entrypoint for comparing two evaluation directories."""
    parser = argparse.ArgumentParser(
        description="Compare two evaluation directories per source using paired bootstrap and exact McNemar tests."
    )
    parser.add_argument("dir_a", help="Baseline evaluation directory containing per_question.jsonl")
    parser.add_argument("dir_b", help="Treatment evaluation directory containing per_question.jsonl")
    parser.add_argument("--sets", nargs="+", default=None, help="Optional subset of source names to compare")
    parser.add_argument("--B", type=int, default=2000, help="Bootstrap resamples (default: 2000)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42)")
    parser.add_argument("--json", action="store_true", help="Emit JSON report to stdout")
    parser.add_argument("--out", default=None, help="Optional path to save JSON report")
    args = parser.parse_args(argv)

    try:
        report = compare_eval_dirs(
            args.dir_a,
            args.dir_b,
            sets=args.sets,
            B=args.B,
            seed=args.seed,
        )
    except (FileNotFoundError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    if args.json:
        print(json.dumps(report, indent=2, ensure_ascii=False))
    else:
        print(format_comparison_report(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
