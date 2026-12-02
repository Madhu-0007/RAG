"""
scripts/nli_audit.py — Blind human audit tool for NLI sentence verdicts.

Usage:
    python scripts/nli_audit.py sample   # Sample 25 sentences (seed 42) -> nli_audit.csv
    python scripts/nli_audit.py agree    # Compute accuracy and Cohen's kappa after labeling
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path
from typing import Any, Dict, List

SEED = 42
DEFAULT_CLAIMS_PATH = "nli_claims.jsonl"
DEFAULT_CSV_PATH = "nli_audit.csv"
DEFAULT_KEY_PATH = "nli_audit_key.json"

LABELS = ("supported", "neutral", "contradicted")
LABEL_ALIASES = {
    "supported": "supported",
    "entailed": "supported",
    "entail": "supported",
    "s": "supported",
    "e": "supported",
    "1": "supported",
    "neutral": "neutral",
    "unsupported": "neutral",
    "n": "neutral",
    "0": "neutral",
    "contradicted": "contradicted",
    "contradiction": "contradicted",
    "c": "contradicted",
    "2": "contradicted",
}


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"Missing claims file: {path}")
    rows: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def normalize_human_label(raw: str) -> str:
    """Map human annotation shorthand to one of supported/neutral/contradicted."""
    cleaned = (raw or "").strip().lower()
    if cleaned not in LABEL_ALIASES:
        raise ValueError(
            f"Unrecognized audit label {raw!r}; expected one of: supported, neutral, contradicted"
        )
    return LABEL_ALIASES[cleaned]


def sample_nli_audit(
    claims_path: str = DEFAULT_CLAIMS_PATH,
    csv_path: str = DEFAULT_CSV_PATH,
    key_path: str = DEFAULT_KEY_PATH,
    n: int = 25,
    seed: int = SEED,
) -> int:
    """Sample n NLI-evaluated answer sentences with a blank human column for blind review."""
    claims = _read_jsonl(Path(claims_path))
    if not claims:
        raise ValueError(f"No claims found in {claims_path}")

    rng = random.Random(seed)
    picked = rng.sample(claims, min(n, len(claims)))

    csv_p = Path(csv_path)
    csv_p.parent.mkdir(parents=True, exist_ok=True)
    with open(csv_p, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["claim_id", "question_id", "question", "sentence", "best_context_window", "human"])
        for row in picked:
            writer.writerow(
                [
                    row["claim_id"],
                    row["question_id"],
                    row["question"],
                    row["sentence"],
                    row.get("best_context_window", ""),
                    "",
                ]
            )

    key_data = {
        row["claim_id"]: {
            "question_id": row["question_id"],
            "sentence": row["sentence"],
            "verdict": row["verdict"],
            "max_p_entail": row.get("max_p_entail"),
            "best_overlap_p_contra": row.get("best_overlap_p_contra"),
        }
        for row in picked
    }
    Path(key_path).write_text(json.dumps(key_data, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {len(picked)} blind NLI audit rows -> {csv_p} (label 'human' as supported/neutral/contradicted)")
    return len(picked)


def compute_nli_agreement(
    csv_path: str = DEFAULT_CSV_PATH,
    key_path: str = DEFAULT_KEY_PATH,
) -> Dict[str, Any]:
    """Compute exact agreement and 3-class Cohen's kappa between human labels and NLI verdicts."""
    key = json.loads(Path(key_path).read_text(encoding="utf-8"))
    with open(csv_path, "r", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if (r.get("human") or "").strip()]

    if not rows:
        raise ValueError(f"No labeled rows found in {csv_path}")

    human_labels = [normalize_human_label(r["human"]) for r in rows]
    nli_labels = [key[r["claim_id"]]["verdict"] for r in rows]
    n = len(human_labels)

    k = sum(h == m for h, m in zip(human_labels, nli_labels))
    po = k / n
    pe = sum((human_labels.count(lbl) / n) * (nli_labels.count(lbl) / n) for lbl in LABELS)
    kappa = (po - pe) / (1.0 - pe) if pe < 1.0 else 1.0
    z = 1.959963984540054
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (po + z2 / (2.0 * n)) / denom
    half = (z * ((po * (1.0 - po) + z2 / (4.0 * n)) / n) ** 0.5) / denom
    ci95 = [round(max(0.0, center - half), 3), round(min(1.0, center + half), 3)]

    result = {
        "n": n,
        "exact_matches": k,
        "accuracy": round(po, 4),
        "accuracy_ci95_wilson": ci95,
        "cohens_kappa": round(kappa, 4),
    }
    print(f"n={n}  exact={k}/{n} ({po:.3f}, 95% Wilson CI [{ci95[0]:.3f}, {ci95[1]:.3f}])  cohens_kappa={kappa:.3f}")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Blind NLI sentence audit sampler & agreement scorer.")
    parser.add_argument("cmd", choices=["sample", "agree"])
    parser.add_argument("--eval-dir", default=".", help="Directory containing nli_claims.jsonl and audit outputs")
    parser.add_argument("--claims", default="")
    parser.add_argument("--csv", default="")
    parser.add_argument("--key", default="")
    parser.add_argument("--n", type=int, default=25)
    args = parser.parse_args()

    eval_dir = Path(args.eval_dir)
    claims_path = args.claims or str(eval_dir / DEFAULT_CLAIMS_PATH)
    csv_path = args.csv or str(eval_dir / DEFAULT_CSV_PATH)
    key_path = args.key or str(eval_dir / DEFAULT_KEY_PATH)

    if args.cmd == "sample":
        sample_nli_audit(claims_path, csv_path, key_path, n=args.n, seed=SEED)
    else:
        compute_nli_agreement(csv_path, key_path)


if __name__ == "__main__":
    main()
