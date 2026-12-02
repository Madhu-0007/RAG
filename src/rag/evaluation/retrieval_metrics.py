"""
retrieval_metrics.py — Unified Information Retrieval evaluation metrics and statistical testing.

This module provides formal IR evaluation metrics for textbook RAG retrieval:
  1. Candidate Hit Rate@K:
     Binary indicator whether at least one relevant candidate chunk was retrieved
     within top K. Denominator across questions is N (number of questions).
  2. Conventional Candidate Recall@K:
     Proportion of all known relevant candidate chunks in the corpus retrieved
     within top K: (|retrieved relevant chunks| / R_q). Only computed when an explicit
     verified candidate denominator R_q > 0 is provided for the query.
  3. Strict Parent Hit Rate@K:
     Binary indicator whether at least one relevant parent section was retrieved
     within top K.
  4. Strict Parent Precision@K:
     Number of unique relevant parent sections in top K divided by K.
     Deduplicates by parent_id so multiple children or duplicates from the same parent
     do not artificially inflate precision.
  5. Strict Parent Recall@K:
     Number of unique relevant parent sections in top K divided by total known
     relevant parent sections P_q: (|retrieved unique relevant parents| / P_q).
     Only computed when an explicit verified parent denominator P_q > 0 exists.
  6. MRR@K (Mean Reciprocal Rank):
     Reciprocal rank (1 / rank) of the first relevant result within top K.
  7. NDCG@K (Normalized Discounted Cumulative Gain):
     Graded relevance ranking metric. For single gold target, evaluated against
     an ideal DCG of grade 3.0 at rank 1.
  8. Paired Bootstrap Resampling:
     Non-parametric hypothesis testing with identical question index resampling
     across comparative configurations to establish 95% confidence intervals and p-values.
"""

import json
import math
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from scipy.stats import binomtest


def _metadata(record: Dict[str, Any]) -> Dict[str, Any]:
    """Normalize raw chunks, parent records, and retriever result wrappers."""
    if not isinstance(record, dict):
        return {}

    # DenseRetriever may return {"chunk": parent_record, "text": ...}
    chunk = record.get("chunk", record)
    if not isinstance(chunk, dict):
        return {}

    metadata = chunk.get("metadata")
    if not isinstance(metadata, dict):
        metadata = {}

    # Support both old and new metadata schemas.
    return {**chunk, **metadata}


def _section_number(value: Any) -> str:
    """Extract section numbers such as 1.1 or 3.2.1."""
    if not value:
        return ""

    match = re.search(r"(?<!\d)(\d+(?:\.\d+)+)", str(value))
    return match.group(1) if match else ""


def _evaluate_single_location(
    gold: Dict[str, Any],
    chunk: Dict[str, Any],
    q_type: str = "conceptual",
    keywords: Optional[List[str]] = None,
) -> Tuple[str, str]:
    """
    Evaluate a chunk against a single gold evidence location dictionary.
    """
    if not isinstance(gold, dict):
        return "irrelevant", "Invalid gold location format"

    meta = _metadata(chunk)

    gold_ch = gold.get("chapter")
    gold_sec = str(gold.get("section") or "").strip()
    gold_pg = gold.get("printed_page")
    gold_parent_id = gold.get("parent_id")

    c_ch = meta.get("chapter_no")
    c_sec = str(meta.get("section_title") or "").strip()
    c_path = str(meta.get("section_path") or "").strip()
    c_sec_no = str(meta.get("section_no") or "")
    c_min_p = meta.get("min_page_no", meta.get("page_start"))
    c_max_p = meta.get("max_page_no", meta.get("page_end"))
    c_parent_id = meta.get("parent_id") or chunk.get("parent_id")

    # Some records keep the text outside the nested chunk.
    c_text = chunk.get("text", "") if isinstance(chunk, dict) else ""
    if not c_text and isinstance(chunk.get("chunk"), dict):
        c_text = chunk["chunk"].get("text", "")

    c_type = meta.get("chunk_type")

    # Chapter match: normalize integer or string comparisons.
    try:
        chapter_matches = (
            gold_ch is not None
            and c_ch is not None
            and int(gold_ch) == int(c_ch)
        )
    except (TypeError, ValueError):
        chapter_matches = (gold_ch is not None and str(gold_ch) == str(c_ch))

    # Page match: allow one printed page of tolerance (+/- 1 page).
    page_matches = False
    if gold_pg is not None and c_min_p is not None and c_max_p is not None:
        try:
            page_matches = (
                int(c_min_p) - 1 <= int(gold_pg) <= int(c_max_p) + 1
            )
        except (TypeError, ValueError):
            pass

    # Section match: check parent_id equality, section number, or section title substring.
    parent_id_matches = bool(
        gold_parent_id and c_parent_id and str(gold_parent_id) == str(c_parent_id)
    )

    gold_sec_no = _section_number(gold_sec)
    candidate_sec_text = f"{c_sec} {c_path}"
    candidate_sec_no = c_sec_no or _section_number(candidate_sec_text)

    section_matches = False
    if parent_id_matches:
        section_matches = True
    elif gold_sec_no and candidate_sec_no:
        section_matches = gold_sec_no == candidate_sec_no
    elif gold_sec and candidate_sec_text:
        section_matches = (
            gold_sec.lower() in candidate_sec_text.lower()
            or candidate_sec_text.lower() in gold_sec.lower()
        )

    # Formula-specific evidence.
    if q_type == "formula":
        formula_info = meta.get("formula_info", {})
        equation_no = (
            formula_info.get("equation_number")
            if isinstance(formula_info, dict)
            else None
        )

        if equation_no and gold_sec and str(equation_no) in gold_sec:
            return "highly_relevant", "Exact target equation match"

        if c_type == "formula" and chapter_matches:
            if page_matches or section_matches:
                return "highly_relevant", "Formula chunk matches gold location"
            return "relevant", "Formula chunk in target chapter"

    # Figure-specific evidence.
    if q_type == "figure":
        figure_info = meta.get("figure_info", {})
        figure_label = (
            figure_info.get("label")
            if isinstance(figure_info, dict)
            else None
        )

        if figure_label and gold_sec:
            if gold_sec.lower() in str(figure_label).lower():
                return "highly_relevant", "Figure label matches target"

        if c_type == "figure" and chapter_matches:
            if page_matches or section_matches:
                return "highly_relevant", "Figure chunk matches gold location"
            return "relevant", "Figure chunk in target chapter"

    # Coordinate hierarchy.
    if chapter_matches:
        if page_matches and section_matches:
            return "highly_relevant", "Chapter, section, and page match"

        if page_matches or section_matches:
            return "relevant", "Target chapter and page or section match"

        return "partially_relevant", "Target chapter matches only"

    # Keyword overlap is only a weak fallback, not a gold-location match.
    if keywords and c_text:
        text_lower = c_text.lower()
        keyword_hits = sum(
            1 for keyword in keywords
            if str(keyword).lower() in text_lower
        )

        if keyword_hits >= 3:
            return (
                "partially_relevant",
                f"Keyword overlap ({keyword_hits} keywords); chapter differs",
            )

    return "irrelevant", "No matching gold evidence location"


def evaluate_chunk(
    q_item: Dict[str, Any],
    chunk: Dict[str, Any]
) -> Tuple[str, str]:
    """
    Judge a retrieved result against the question's gold evidence location(s).

    Supports both legacy single `gold_evidence` schema and modern `evidence_locations` list.
    When `evidence_locations` is present:
      - STRICT FILTER: Only entries with verification_status == 'verified' are considered.
      - Locations marked 'pending', 'rejected', or missing verification_status are excluded.
      - Chunks are evaluated against all verified locations; the highest relevance grade wins.

    Labels:
      highly_relevant: chapter, section, and page match (grade 3)
      relevant: chapter plus section or page match (grade 2)
      partially_relevant: chapter-only or strong keyword match (grade 1)
      irrelevant: no useful evidence-location match (grade 0)
    """
    q_type = q_item.get("question_type", "conceptual")
    keywords = q_item.get("keywords", [])

    # Check for evidence_locations list
    evidence_locations = q_item.get("evidence_locations")

    locations_to_check: List[Dict[str, Any]] = []
    if isinstance(evidence_locations, list) and evidence_locations:
        # Strictly filter for verification_status == 'verified'
        verified = [
            loc for loc in evidence_locations
            if isinstance(loc, dict) and loc.get("verification_status") == "verified"
        ]
        locations_to_check = verified
        if not locations_to_check:
            # If evidence_locations was explicitly provided but none are verified,
            # and no separate gold_evidence exists, return irrelevant
            if "gold_evidence" not in q_item:
                return "irrelevant", "No verified evidence location found (all pending or rejected)"

    if not locations_to_check:
        gold = q_item.get("gold_evidence")
        if isinstance(gold, dict) and gold:
            locations_to_check = [gold]

    if not locations_to_check:
        return "irrelevant", "No evidence location specified"

    best_label = "irrelevant"
    best_reason = "No matching gold evidence location"
    best_grade = 0

    grade_map = {
        "highly_relevant": 3,
        "relevant": 2,
        "partially_relevant": 1,
        "irrelevant": 0,
    }

    for loc in locations_to_check:
        label, reason = _evaluate_single_location(loc, chunk, q_type=q_type, keywords=keywords)
        grade = grade_map.get(label, 0)
        if grade > best_grade:
            best_grade = grade
            best_label = label
            best_reason = reason
            if best_grade == 3:
                break  # Maximum possible grade

    return best_label, best_reason


def compute_dcg_at_k(grades: List[int], k: int) -> float:
    """
    Calculate Discounted Cumulative Gain at rank K.
    Formula: DCG@K = sum((2^rel_i - 1) / log2(i + 1)) for i = 1 to K (1-indexed).
    """
    if k < 1:
        return 0.0
    dcg = 0.0
    for i, rel in enumerate(grades[:k], start=1):
        if rel > 0:
            gain = (2.0 ** rel) - 1.0
            discount = math.log2(i + 1)
            dcg += gain / discount
    return dcg


def compute_ndcg_at_k(
    grades: List[int],
    k: int,
    ideal_grades: Optional[List[int]] = None
) -> float:
    """
    Calculate mathematically correct cumulative graded NDCG@K.
    Formula: NDCG@K = DCG@K / IDCG@K.

    IDCG@K is calculated by sorting the available relevance grades in descending order.
    If ideal_grades is provided, uses ideal_grades; otherwise sorts available grades from `grades`.
    Safely returns 0.0 if IDCG is zero (e.g. empty list or all grades are 0).
    """
    if k < 1:
        return 0.0

    actual = list(grades)[:k]
    dcg = compute_dcg_at_k(actual, k=k)

    if ideal_grades is not None:
        sorted_ideal = sorted(ideal_grades, reverse=True)[:k]
    else:
        sorted_ideal = sorted(grades, reverse=True)[:k]

    idcg = compute_dcg_at_k(sorted_ideal, k=k)
    if idcg <= 0.0:
        return 0.0

    return min(1.0, dcg / idcg)


def compute_retrieval_metrics(
    questions_data: List[Dict[str, Any]],
    mode: str = "strict",
    k: int = 5
) -> Dict[str, Any]:
    """
    Calculate comprehensive retrieval metrics.

    Metrics computed:
      - candidate_hit_rate@K: 1 if at least one candidate in top K is relevant, else 0.
      - parent_hit_rate@K: 1 if at least one parent in top K is relevant, else 0.
      - parent_precision@K: unique relevant parents in top K divided by K (parent-chunk density).
        Deduplicates by parent_id so duplicates never count as separate hits.
      - MRR@K: Reciprocal rank of the first relevant result.
      - NDCG@K: Mathematically correct cumulative graded NDCG@K (2^rel - 1) / log2(i + 1).
      - legacy_ndcg@K: Preserved first-hit discounted rank measure for historical comparisons.
      - top1_accuracy: 1 if rank 1 is relevant, else 0.
      - candidate_recall@K: (|retrieved relevant chunks| / R_q), included ONLY when
        a verified candidate denominator R_q > 0 is provided.
      - parent_recall@K: (|retrieved unique relevant parents| / P_q), included ONLY when
        a verified parent denominator P_q > 0 is provided.

    Backward compatibility aliases:
      - hit_rate@K -> candidate_hit_rate@K
      - precision@K -> parent_precision@K
      - recall@K -> hit_rate@K (legacy single-gold hit measure preserved for compatibility)
    """
    if k < 1:
        raise ValueError("k must be at least 1")

    if mode not in {"strict", "lenient"}:
        raise ValueError("mode must be 'strict' or 'lenient'")

    candidate_hits = []
    parent_hits = []
    parent_precisions = []
    reciprocal_ranks = []
    ndcgs = []
    legacy_ndcgs = []
    top1_hits = []

    candidate_recalls = []
    parent_recalls = []
    has_candidate_denominators = False
    has_parent_denominators = False

    for question in questions_data:
        retrieved = question.get("retrieved", [])[:k]

        candidate_grades = []
        for result in retrieved:
            label = result.get("relevance_label", "irrelevant")
            if label == "highly_relevant":
                grade = 3
            elif label == "relevant":
                grade = 2
            elif label == "partially_relevant" and mode == "lenient":
                grade = 1
            else:
                grade = 0
            candidate_grades.append(grade)

        candidate_binary = [1 if g > 0 else 0 for g in candidate_grades]
        c_found = any(candidate_binary)
        candidate_hits.append(1.0 if c_found else 0.0)

        # First rank for MRR
        first_rank = next(
            (rank for rank, val in enumerate(candidate_binary, start=1) if val),
            None
        )
        reciprocal_ranks.append(1.0 / first_rank if first_rank is not None else 0.0)
        top1_hits.append(1.0 if candidate_binary and candidate_binary[0] else 0.0)

        # Mathematically correct cumulative graded NDCG@K
        ideal_g = (
            question.get("ideal_grades")
            or question.get("gold_grades")
            or (
                [3] * len(question.get("gold_chunk_ids", []))
                if isinstance(question.get("gold_chunk_ids"), list) and question.get("gold_chunk_ids")
                else None
            )
        )
        ndcg_val = compute_ndcg_at_k(candidate_grades, k=k, ideal_grades=ideal_g)
        ndcgs.append(ndcg_val)

        # Legacy first-hit NDCG for comparative analysis
        if first_rank is None:
            legacy_ndcgs.append(0.0)
        else:
            first_grade = candidate_grades[first_rank - 1]
            dcg_legacy = first_grade / math.log2(first_rank + 1)
            ideal_dcg = 3.0
            legacy_ndcgs.append(min(1.0, dcg_legacy / ideal_dcg))

        # Parent-level calculations with parent_id deduplication
        seen_relevant_parents = set()
        unique_relevant_parent_count = 0

        for idx, result in enumerate(retrieved):
            grade = candidate_grades[idx]
            if grade > 0:
                meta = _metadata(result) if isinstance(result, dict) else {}
                pid = (
                    result.get("parent_id")
                    or (result.get("chunk", {}) if isinstance(result.get("chunk"), dict) else {}).get("parent_id")
                    or meta.get("parent_id")
                )

                if pid is not None:
                    if pid not in seen_relevant_parents:
                        seen_relevant_parents.add(pid)
                        unique_relevant_parent_count += 1
                else:
                    # If parent_id is absent (e.g. synthetic test chunks), count directly
                    unique_relevant_parent_count += 1

        parent_hit = 1.0 if unique_relevant_parent_count > 0 else 0.0
        parent_hits.append(parent_hit)
        # Precision@K divides by K
        parent_precisions.append(unique_relevant_parent_count / k)

        # Conventional Candidate Recall@K (if R_q provided)
        r_q = (
            question.get("total_relevant_chunks")
            or question.get("candidate_denominator")
            or (len(question.get("gold_chunk_ids", [])) if isinstance(question.get("gold_chunk_ids"), list) and question.get("gold_chunk_ids") else None)
        )
        if r_q is not None and r_q > 0:
            has_candidate_denominators = True
            c_retrieved_rel = sum(candidate_binary)
            candidate_recalls.append(min(1.0, c_retrieved_rel / float(r_q)))

        # Conventional Parent Recall@K (if P_q provided)
        p_q = (
            question.get("total_relevant_parents")
            or question.get("parent_denominator")
            or (len(question.get("gold_parent_ids", [])) if isinstance(question.get("gold_parent_ids"), list) and question.get("gold_parent_ids") else None)
            or (len(question.get("verified_parent_ids", [])) if isinstance(question.get("verified_parent_ids"), list) and question.get("verified_parent_ids") else None)
        )
        if p_q is not None and p_q > 0:
            has_parent_denominators = True
            parent_recalls.append(min(1.0, unique_relevant_parent_count / float(p_q)))

    count = len(questions_data)
    if count == 0:
        base_results = {
            f"precision@{k}": 0.0,
            f"recall@{k}": 0.0,
            f"mrr@{k}": 0.0,
            f"ndcg@{k}": 0.0,
            f"legacy_ndcg@{k}": 0.0,
            f"hit_rate@{k}": 0.0,
            f"candidate_hit_rate@{k}": 0.0,
            f"parent_hit_rate@{k}": 0.0,
            f"parent_precision@{k}": 0.0,
            "top1_accuracy": 0.0,
            "evaluated_questions": 0,
        }
        if has_candidate_denominators:
            base_results[f"candidate_recall@{k}"] = 0.0
        if has_parent_denominators:
            base_results[f"parent_recall@{k}"] = 0.0
        return base_results

    out: Dict[str, Any] = {
        # Core standardized metrics
        f"candidate_hit_rate@{k}": round(sum(candidate_hits) / count, 4),
        f"parent_hit_rate@{k}": round(sum(parent_hits) / count, 4),
        f"parent_precision@{k}": round(sum(parent_precisions) / count, 4),
        f"mrr@{k}": round(sum(reciprocal_ranks) / count, 4),
        f"ndcg@{k}": round(sum(ndcgs) / count, 4),
        f"legacy_ndcg@{k}": round(sum(legacy_ndcgs) / count, 4),
        "top1_accuracy": round(sum(top1_hits) / count, 4),
        "evaluated_questions": count,
        # Legacy aliases (preserving backward compatibility)
        f"hit_rate@{k}": round(sum(candidate_hits) / count, 4),
        f"precision@{k}": round(sum(parent_precisions) / count, 4),
        f"recall@{k}": round(sum(candidate_hits) / count, 4),  # Preserved as hit-rate alias
    }

    if has_candidate_denominators and candidate_recalls:
        out[f"candidate_recall@{k}"] = round(sum(candidate_recalls) / len(candidate_recalls), 4)

    if has_parent_denominators and parent_recalls:
        out[f"parent_recall@{k}"] = round(sum(parent_recalls) / len(parent_recalls), 4)

    return out


def compute_question_metric(
    question: Dict[str, Any],
    metric: str = "hit_rate",
    mode: str = "strict",
    k: int = 4
) -> float:
    """
    Extract a single metric score for one evaluated question.
    Useful for question-level analysis and paired bootstrap testing.
    """
    res = compute_retrieval_metrics([question], mode=mode, k=k)
    target_key = metric if "@" in metric or metric in res else f"{metric}@{k}"
    return float(res.get(target_key, 0.0))


DEICTIC_DEV_IDS = frozenset({
    "097a45aa",
    "0614f8c9",
    "bd35cbb3",
    "e1818985_759e",
    "e1818985_1bb1",
})

_BINARY_METRIC_PREFIXES = (
    "hit@",
    "false_refusal_rate",
    "unanswerable_refusal_rate",
    "has_contradiction",
    "faithfulness_short_answer",
)

_NON_METRIC_KEYS = frozenset({
    "id",
    "type",
    "src",
    "answerable",
    "eval_status",
    "faithfulness_status",
    "extracted_citations",
    "citation_count",
    "faithfulness_error",
    "pipeline_error",
    "short_answer_faithfulness_status",
    "short_answer_faithfulness_method",
    "short_answer_faithfulness_detail",
    "n_claims",
    "nli_entailed_count",
    "nli_neutral_count",
    "nli_contradicted_count",
})


def _round_p_value(p_val: float) -> float:
    """Round p-value to 4 decimals without underflowing positive values to 0.0."""
    if p_val <= 0.0:
        return 0.0
    rounded = round(float(p_val), 4)
    return rounded if rounded > 0.0 else round(float(p_val), 6)


def _smoothed_two_sided_p(boot_deltas: np.ndarray, obs_delta: float, B: int) -> float:
    """Compute smoothed two-sided empirical bootstrap p-value via (count + 1) / (B + 1)."""
    if obs_delta > 0.0:
        count_opposite = int(np.sum(boot_deltas <= 0.0))
        raw_p = min(1.0, 2.0 * (count_opposite + 1) / float(B + 1))
    elif obs_delta < 0.0:
        count_opposite = int(np.sum(boot_deltas >= 0.0))
        raw_p = min(1.0, 2.0 * (count_opposite + 1) / float(B + 1))
    else:
        raw_p = 1.0
    return _round_p_value(raw_p)


def _bootstrap_mean_deltas(diffs: np.ndarray, B: int, seed: int) -> np.ndarray:
    """Generate vectorized paired bootstrap mean differences using numpy default_rng."""
    n = len(diffs)
    rng = np.random.default_rng(seed)
    max_elements = 5_000_000
    if B * n <= max_elements:
        idx = rng.integers(0, n, size=(B, n))
        return diffs[idx].mean(axis=1)

    chunk_size = max(1, max_elements // n)
    chunks = []
    for start in range(0, B, chunk_size):
        m = min(chunk_size, B - start)
        idx = rng.integers(0, n, size=(m, n))
        chunks.append(diffs[idx].mean(axis=1))
    return np.concatenate(chunks)


def paired_bootstrap_test(
    scores_a: Sequence[float],
    scores_b: Sequence[float],
    n_resamples: int = 1000,
    ci_level: float = 0.95,
    random_seed: int = 42,
) -> Dict[str, Any]:
    """
    Perform vectorized paired bootstrap hypothesis testing on two aligned score arrays.

    Uses identical resampled question indices across both configurations
    for every bootstrap sample to compute the distribution of score differences
    and applies (count + 1) / (B + 1) smoothing to the two-sided p-value.

    Parameters:
      scores_a: Baseline per-question score list.
      scores_b: Treatment / optimized per-question score list.
      n_resamples: Number of bootstrap iterations (default: 1000).
      ci_level: Confidence level for the interval (default: 0.95).
      random_seed: Random seed for reproducible resampling.

    Returns:
      Dictionary containing mean baseline, mean treatment, mean difference,
      confidence interval [ci_lower, ci_upper], p_value, and significance indicator.
    """
    if len(scores_a) != len(scores_b):
        raise ValueError(
            f"Score lists must be equal length: got {len(scores_a)} and {len(scores_b)}"
        )

    n = len(scores_a)
    if n == 0:
        raise ValueError("Cannot perform bootstrap test on empty score lists")
    if n_resamples < 1:
        raise ValueError(f"n_resamples must be >= 1, got {n_resamples}")
    if not (0.0 < ci_level < 1.0):
        raise ValueError(f"ci_level must be in (0, 1), got {ci_level}")

    arr_a = np.asarray(scores_a, dtype=np.float64)
    arr_b = np.asarray(scores_b, dtype=np.float64)
    mean_a = float(np.mean(arr_a))
    mean_b = float(np.mean(arr_b))
    obs_diff = float(mean_b - mean_a)
    diffs = arr_b - arr_a

    boot_diffs = _bootstrap_mean_deltas(diffs, B=n_resamples, seed=random_seed)

    alpha = 1.0 - ci_level
    ci_lower_val, ci_upper_val = np.percentile(
        boot_diffs,
        [100.0 * (alpha / 2.0), 100.0 * (1.0 - alpha / 2.0)],
    )
    ci_lower = float(ci_lower_val)
    ci_upper = float(ci_upper_val)

    p_value = _smoothed_two_sided_p(boot_diffs, obs_diff, n_resamples)
    statistically_significant = bool(ci_lower > 0.0 or ci_upper < 0.0)

    return {
        "n_questions": n,
        "n_resamples": n_resamples,
        "ci_level": ci_level,
        "mean_baseline": round(mean_a, 4),
        "mean_treatment": round(mean_b, 4),
        "mean_difference": round(obs_diff, 4),
        "ci_lower": round(ci_lower, 4),
        "ci_upper": round(ci_upper, 4),
        "p_value": p_value,
        "statistically_significant": statistically_significant,
    }


def paired_bootstrap_retrieval(
    baseline_questions: List[Dict[str, Any]],
    treatment_questions: List[Dict[str, Any]],
    metric: str = "hit_rate",
    mode: str = "strict",
    k: int = 4,
    n_resamples: int = 1000,
    ci_level: float = 0.95,
    random_seed: int = 42,
) -> Dict[str, Any]:
    """
    Convenience wrapper to perform paired bootstrap testing directly on two
    lists of evaluated question dictionaries.
    """
    if len(baseline_questions) != len(treatment_questions):
        raise ValueError("Baseline and treatment question lists must have the same length")

    scores_a = [
        compute_question_metric(q, metric=metric, mode=mode, k=k)
        for q in baseline_questions
    ]
    scores_b = [
        compute_question_metric(q, metric=metric, mode=mode, k=k)
        for q in treatment_questions
    ]

    result = paired_bootstrap_test(
        scores_a,
        scores_b,
        n_resamples=n_resamples,
        ci_level=ci_level,
        random_seed=random_seed,
    )
    result["metric"] = metric
    result["k"] = k
    return result


def _load_per_question_rows(eval_dir: Union[str, Path]) -> List[Dict[str, Any]]:
    """Load and validate per_question.jsonl from an evaluation directory."""
    path = Path(eval_dir) / "per_question.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"Missing per_question.jsonl in {eval_dir}")

    rows: List[Dict[str, Any]] = []
    seen_keys = set()
    with open(path, "r", encoding="utf-8") as f:
        for line_no, raw in enumerate(f, start=1):
            text = raw.strip()
            if not text:
                continue
            row = json.loads(text)
            qid = row.get("id")
            if not qid:
                raise ValueError(f"Row {line_no} in {path} is missing 'id'")
            src = row.get("src") or "default"
            key = (str(src), str(qid))
            if key in seen_keys:
                raise ValueError(f"Duplicate (src, id) key {key} in {path}")
            seen_keys.add(key)
            normalized = dict(row)
            normalized["id"] = str(qid)
            normalized["src"] = str(src)
            if "answerable" not in normalized:
                normalized["answerable"] = normalized.get("type") != "unanswerable"
            rows.append(normalized)
    return rows


def _is_finite_number(val: Any) -> bool:
    """Return True if val is a finite int/float (excluding bool)."""
    if val is None or isinstance(val, bool) or not isinstance(val, (int, float)):
        return False
    return math.isfinite(float(val))


def _is_binary_metric(key: str, vals_a: Sequence[float], vals_b: Sequence[float]) -> bool:
    """Identify binary 0/1 proportion metrics eligible for exact McNemar testing."""
    if not (key in _BINARY_METRIC_PREFIXES or any(key.startswith(p) for p in _BINARY_METRIC_PREFIXES)):
        return False
    return all(v in (0.0, 1.0) for v in vals_a) and all(v in (0.0, 1.0) for v in vals_b)


def _mcnemar_exact(vals_a: Sequence[float], vals_b: Sequence[float]) -> Tuple[int, int, float]:
    """Compute discordant counts (n01, n10) and exact two-sided McNemar p-value."""
    n01 = sum(1 for a, b in zip(vals_a, vals_b) if a == 0.0 and b == 1.0)
    n10 = sum(1 for a, b in zip(vals_a, vals_b) if a == 1.0 and b == 0.0)
    n_disc = n01 + n10
    if n_disc == 0:
        return n01, n10, 1.0
    res = binomtest(k=min(n01, n10), n=n_disc, p=0.5, alternative="two-sided")
    return n01, n10, float(res.pvalue)


def _cluster_paired_bootstrap_rate(
    num_a: np.ndarray,
    denom_a: np.ndarray,
    num_b: np.ndarray,
    denom_b: np.ndarray,
    B: int,
    seed: int,
) -> Dict[str, Any]:
    """Run cluster-paired bootstrap by question ID for ratio metrics sum(num)/sum(denom)."""
    n = len(num_a)
    obs_a = float(num_a.sum() / denom_a.sum())
    obs_b = float(num_b.sum() / denom_b.sum())
    obs_delta = obs_b - obs_a

    rng = np.random.default_rng(seed)
    max_elements = 5_000_000
    if B * n <= max_elements:
        idx = rng.integers(0, n, size=(B, n))
        boot_a = num_a[idx].sum(axis=1) / denom_a[idx].sum(axis=1)
        boot_b = num_b[idx].sum(axis=1) / denom_b[idx].sum(axis=1)
        boot_deltas = boot_b - boot_a
    else:
        chunk_size = max(1, max_elements // n)
        chunks = []
        for start in range(0, B, chunk_size):
            m = min(chunk_size, B - start)
            idx = rng.integers(0, n, size=(m, n))
            boot_a = num_a[idx].sum(axis=1) / denom_a[idx].sum(axis=1)
            boot_b = num_b[idx].sum(axis=1) / denom_b[idx].sum(axis=1)
            chunks.append(boot_b - boot_a)
        boot_deltas = np.concatenate(chunks)

    lo, hi = np.percentile(boot_deltas, [2.5, 97.5])
    return {
        "mean_a": round(obs_a, 4),
        "mean_b": round(obs_b, 4),
        "delta": round(obs_delta, 4),
        "ci95_delta": [round(float(lo), 4), round(float(hi), 4)],
        "p_value": _smoothed_two_sided_p(boot_deltas, obs_delta, B),
    }


def _compare_micro_nli(
    map_a: Dict[str, Dict[str, Any]],
    map_b: Dict[str, Dict[str, Any]],
    B: int,
    seed: int,
) -> Optional[Dict[str, Any]]:
    """Compute cluster-paired bootstrap comparison for micro NLI claim rates."""
    def _has_claims(row: Dict[str, Any]) -> bool:
        nc = row.get("n_claims")
        return _is_finite_number(nc) and int(nc) > 0

    ids_a = {qid for qid, row in map_a.items() if _has_claims(row)}
    ids_b = {qid for qid, row in map_b.items() if _has_claims(row)}
    if not ids_a and not ids_b:
        return None

    paired_ids = sorted(ids_a & ids_b)
    only_in_a = sorted(ids_a - ids_b)
    only_in_b = sorted(ids_b - ids_a)

    base_meta: Dict[str, Any] = {
        "n_a": len(ids_a),
        "n_b": len(ids_b),
        "n_paired": len(paired_ids),
        "only_in_a": only_in_a,
        "only_in_b": only_in_b,
    }
    if not paired_ids:
        return base_meta

    claims_a = np.asarray([float(map_a[qid]["n_claims"]) for qid in paired_ids], dtype=np.float64)
    claims_b = np.asarray([float(map_b[qid]["n_claims"]) for qid in paired_ids], dtype=np.float64)
    base_meta["claims_a"] = int(claims_a.sum())
    base_meta["claims_b"] = int(claims_b.sum())

    rate_fields = (
        ("entailed_rate", "nli_entailed_count"),
        ("neutral_rate", "nli_neutral_count"),
        ("contradicted_rate", "nli_contradicted_count"),
    )
    for rate_name, count_key in rate_fields:
        num_a = np.asarray([float(map_a[qid].get(count_key, 0)) for qid in paired_ids], dtype=np.float64)
        num_b = np.asarray([float(map_b[qid].get(count_key, 0)) for qid in paired_ids], dtype=np.float64)
        rate_res = _cluster_paired_bootstrap_rate(num_a, claims_a, num_b, claims_b, B=B, seed=seed)
        base_meta[rate_name] = {
            "n_a": len(ids_a),
            "n_b": len(ids_b),
            "n_paired": len(paired_ids),
            "only_in_a": only_in_a,
            "only_in_b": only_in_b,
            "claims_a": int(claims_a.sum()),
            "claims_b": int(claims_b.sum()),
            **rate_res,
        }
    return base_meta


def _compare_slice(
    rows_a: List[Dict[str, Any]],
    rows_b: List[Dict[str, Any]],
    source: str,
    split: str,
    B: int,
    seed: int,
) -> Dict[str, Any]:
    """Align rows strictly by id within one (source, split) slice and compare all metrics."""
    map_a = {r["id"]: r for r in rows_a}
    map_b = {r["id"]: r for r in rows_b}
    paired_ids = sorted(set(map_a) & set(map_b))
    only_in_a = sorted(set(map_a) - set(map_b))
    only_in_b = sorted(set(map_b) - set(map_a))

    metric_keys = sorted({
        k
        for r in rows_a + rows_b
        for k, v in r.items()
        if k not in _NON_METRIC_KEYS and _is_finite_number(v)
    })

    metrics_out: Dict[str, Dict[str, Any]] = {}
    for m_key in metric_keys:
        valid_a = {qid for qid, r in map_a.items() if _is_finite_number(r.get(m_key))}
        valid_b = {qid for qid, r in map_b.items() if _is_finite_number(r.get(m_key))}
        m_paired = sorted(valid_a & valid_b)
        m_only_a = sorted(valid_a - valid_b)
        m_only_b = sorted(valid_b - valid_a)

        if not m_paired:
            metrics_out[m_key] = {
                "n_a": len(valid_a),
                "n_b": len(valid_b),
                "n_paired": 0,
                "only_in_a": m_only_a,
                "only_in_b": m_only_b,
                "mean_a": None,
                "mean_b": None,
                "delta": None,
                "ci95_delta": None,
                "p_value": None,
            }
            continue

        vals_a = [float(map_a[qid][m_key]) for qid in m_paired]
        vals_b = [float(map_b[qid][m_key]) for qid in m_paired]
        boot = paired_bootstrap_test(
            vals_a,
            vals_b,
            n_resamples=B,
            ci_level=0.95,
            random_seed=seed,
        )
        m_entry: Dict[str, Any] = {
            "n_a": len(valid_a),
            "n_b": len(valid_b),
            "n_paired": len(m_paired),
            "only_in_a": m_only_a,
            "only_in_b": m_only_b,
            "mean_a": boot["mean_baseline"],
            "mean_b": boot["mean_treatment"],
            "delta": boot["mean_difference"],
            "ci95_delta": [boot["ci_lower"], boot["ci_upper"]],
            "p_value": boot["p_value"],
        }
        if _is_binary_metric(m_key, vals_a, vals_b):
            n01, n10, mcnemar_p = _mcnemar_exact(vals_a, vals_b)
            m_entry["n01"] = n01
            m_entry["n10"] = n10
            m_entry["mcnemar_p"] = mcnemar_p
        metrics_out[m_key] = m_entry

    nli_micro = _compare_micro_nli(map_a, map_b, B=B, seed=seed) if split != "unanswerable" else None
    return {
        "source": source,
        "split": split,
        "n_a": len(map_a),
        "n_b": len(map_b),
        "n_paired": len(paired_ids),
        "only_in_a": only_in_a,
        "only_in_b": only_in_b,
        "metrics": metrics_out,
        "nli_micro": nli_micro,
    }


def _resolve_source_views(
    rows_a: List[Dict[str, Any]],
    rows_b: List[Dict[str, Any]],
    sets: Optional[Sequence[str]],
) -> List[Tuple[str, List[Dict[str, Any]], List[Dict[str, Any]]]]:
    """Group rows strictly per source (never pooling across sources) with optional dev views."""
    by_src_a: Dict[str, List[Dict[str, Any]]] = {}
    by_src_b: Dict[str, List[Dict[str, Any]]] = {}
    for r in rows_a:
        by_src_a.setdefault(r["src"], []).append(r)
    for r in rows_b:
        by_src_b.setdefault(r["src"], []).append(r)

    literal_sources = sorted(set(by_src_a) | set(by_src_b))
    views: Dict[str, Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]] = {
        s: (by_src_a.get(s, []), by_src_b.get(s, []))
        for s in literal_sources
    }

    if "dev" in views and "dev_non_deictic" not in views:
        dev_a, dev_b = views["dev"]
        if any(r["id"] in DEICTIC_DEV_IDS for r in dev_a + dev_b) or (sets and "dev_non_deictic" in sets):
            views["dev_non_deictic"] = (
                [r for r in dev_a if r["id"] not in DEICTIC_DEV_IDS],
                [r for r in dev_b if r["id"] not in DEICTIC_DEV_IDS],
            )

    if sets and "dev2_fast" in sets and "dev2_fast" not in views and "dev2" in views:
        fast_path = Path("evaluation/testdata/dev_fast_ids.json")
        if fast_path.exists():
            fast_ids = set(json.loads(fast_path.read_text(encoding="utf-8")).get("ids", []))
            d2_a, d2_b = views["dev2"]
            views["dev2_fast"] = (
                [r for r in d2_a if r["id"] in fast_ids],
                [r for r in d2_b if r["id"] in fast_ids],
            )

    if sets is not None:
        ordered_names = [s for s in sets if s in views]
    else:
        ordered_names = sorted(views)

    return [(name, views[name][0], views[name][1]) for name in ordered_names]


def compare_eval_dirs(
    dir_a: Union[str, Path],
    dir_b: Union[str, Path],
    sets: Optional[Sequence[str]] = None,
    B: int = 2000,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Compare two isolated evaluation directories strictly per source and answerability split.

    Reads `per_question.jsonl` from `dir_a` and `dir_b`, aligns records strictly by `(src, id)`
    without ever pooling heterogeneous benchmark sources, and computes paired bootstrap CIs,
    smoothed two-sided p-values, exact McNemar tests for binary 0/1 metrics, and cluster-paired
    bootstrap comparisons by question ID for micro NLI claim rates.
    """
    if B < 1:
        raise ValueError(f"B must be >= 1, got {B}")

    rows_a = _load_per_question_rows(dir_a)
    rows_b = _load_per_question_rows(dir_b)

    source_views = _resolve_source_views(rows_a, rows_b, sets=sets)
    comparisons: Dict[str, Dict[str, Any]] = {}
    sources_compared: List[str] = []

    for src, src_a, src_b in source_views:
        sources_compared.append(src)
        comparisons[src] = _compare_slice(src_a, src_b, source=src, split="all", B=B, seed=seed)

        ans_a = [r for r in src_a if bool(r.get("answerable", True))]
        ans_b = [r for r in src_b if bool(r.get("answerable", True))]
        if ans_a or ans_b:
            comparisons[f"{src}:answerable"] = _compare_slice(
                ans_a, ans_b, source=src, split="answerable", B=B, seed=seed
            )

        unans_a = [r for r in src_a if not bool(r.get("answerable", True))]
        unans_b = [r for r in src_b if not bool(r.get("answerable", True))]
        if unans_a or unans_b:
            comparisons[f"{src}:unanswerable"] = _compare_slice(
                unans_a, unans_b, source=src, split="unanswerable", B=B, seed=seed
            )

    return {
        "dir_a": str(dir_a),
        "dir_b": str(dir_b),
        "B": B,
        "seed": seed,
        "reporting_mode": "per_source_only",
        "pooled_combined_omitted": True,
        "sources_present": sources_compared,
        "comparisons": comparisons,
    }
