# Modular Textbook RAG

A fully local, offline Retrieval-Augmented Generation (RAG) system for academic textbooks, implemented and evaluated on Richard S. Sutton and Andrew G. Barto's *Reinforcement Learning: An Introduction* (2nd Edition).

---

## Architecture

The `v2-fixes` pipeline pairs **Deterministic TeX Math-Repaired Ingestion** and **Structure-Based Parent-Child Chunking** with **Deterministic Query Decomposition**, **Hybrid BM25 + Query-Only BGE RRF Retrieval**, **Explicit Figure/Table/Equation & Section/Example Matching**, **Conditional Parent CrossEncoder Reranking**, a **Retrieval-Confidence Abstention Gate**, and deterministic local Ollama generation (`gemma3:4b`) with a **Strict JSON Grounding Verifier & Sanitizer**:

```
[Textbook PDF]
       │
       ▼ (PyMuPDF / PyMuPDF4LLM + math_repair.py + --caption-missing via gemma3:4b vision)
[Clean Markdown, Tables, 242 Figures & 276 Formulas (0 \ufffd chars) + SHA-256 Caption Cache]
       │
       ▼ (Structure-Aware Parent-Child Splitter + Formula Ownership Deduplication)
[1,333 Child Chunks (Text/Table/Fig/Eq)] ──► [258 Parent Sections (150-700w)]
       │                                                 │
       ├──► Deterministic Query Decomposer (multi-ref / comparison / multi-question)
       ├──► Dense Search (BGE-small query-only + data/chroma_v2/, N=40)
       ├──► Sparse BM25 (dot/hyphen-preserving, N=40)
       └──► Label / Section / Example RRF Boost
                 │
                 ▼ (Reciprocal Rank Fusion, RRF k=60)
         [Fused Child Candidates] ──► [Parent Expansion (Top 10 / Budget 3600w)]
                                                         │
                                                         ▼ (Conditional: non-label text/formula/table)
                                             [CrossEncoder Reranker (MiniLM-L-6-v2, 1600c/1200s)]
                                                         │
                                                         ▼ (Top K=5 parents)
                                             [Abstention Gate (CE / cov_idf / dense)]
                                                 ├──► (Low confidence) Immediate Refusal (0 LLM calls)
                                                 ▼
                                             [Context Assembler (SHA-256 dedup & artifact cleanup)]
                                                         │
                                                         ▼ (Ollama gemma3:4b, temp=0.0, seed=42)
                                             [Strict JSON Verifier + Leak Sanitizer (<=1 repair)]
                                                         │
                                                         ▼
                                             [Citation-Grounded Answer]
```

### Key Components

1. **Math-Aware PDF Ingestion & Vision Captioning (`src/rag/ingestion/`):**
   - Extracts Markdown with printed-page markers (`<!--page:X:pdfY-->`), renders figures (`150` DPI PNG) and display math regions (`200` DPI PNG).
   - `math_repair.py` decodes CMEX10/CMSY/MSBM Type-1 glyphs and reconstructs 2D fractions/limits/subscripts deterministically (`0` `\ufffd` chars across all `352` pages and `276` formulas).
   - `caption_missing_figures()` supports selective sequential vision captioning (`--caption-missing`, `CAPTION_MIN_HEIGHT=120`, `CAPTION_NUM_CTX=2048`) cached by image SHA-256 hash in `data/captions.json` (`242` images).
2. **Structure-Based Parent-Child Chunking (`src/rag/chunking/`):**
   - Splits textbook sections on Markdown headings (including Unicode starred `∗` sections) into `258` parent sections (`150`–`700` words) and `1,333` modality-specific child chunks (`text`, `table`, `figure`, and `formula` with single-parent `assign_formula_chunks()` ownership).
3. **Query-Only BGE Embeddings & Vector Storage (`src/rag/embeddings/`, `src/rag/indexing/`):**
   - `BAAI/bge-small-en-v1.5` (384-d, L2-normalized, `batch_size=8` CPU) with `QUERY_INSTRUCTION_ONLY_FOR_QUERIES: true` stored in ChromaDB ([`data/chroma_v2/`](data/chroma_v2/), collection `textbooks`, `instruction_mode="query_only"`).
   - Process-wide `_EMBEDDINGS_CACHE` eliminates redundant HuggingFace model loads.
4. **Query Decomposition, Hybrid Retrieval & Conditional Reranking (`src/rag/retrieval/`):**
   - `DenseRetriever` routes to `HybridRetriever` when `RETRIEVAL_MODE: "hybrid"`, sharing loaded chunks, parents, and `VectorStore`.
   - Rule-based `decompose_query()` splits multi-reference, comparison, and multi-question queries into sub-queries fused before parent expansion while scoring reranking and confidence strictly on the full original query.
   - Fuses top-`40` Dense and top-`40` dot-preserving BM25 candidates (`BM25_ALLOW_MATH_SYMBOLS: false`) via RRF (`k=60`, equal weights `1.0`/`1.0`), adds `LABEL_MATCH_BOOST: 0.05` (`Figure`/`Table`/`Equation`) and `SECTION_EXAMPLE_BOOST: 0.03` (`Section`/`Example`), expands to distinct parents (`TOP_K: 5`, `MAX_PARENTS: 5`, `MAX_CONTEXT_WORDS: 3600`), and conditionally reranks top-`10` parents with `cross-encoder/ms-marco-MiniLM-L-6-v2` (`RERANKER_WEIGHT: 0.5`, `RERANKER_CE_RRF_K: 60`, `1600` chars / `1200` stride / max `2` windows / top `5` candidates `<=512` tokens, `RERANKER_INCLUDE_TABLES: true`).
5. **Abstention Gate, Context Assembly, Generation & Verifier (`src/rag/generation/`):**
   - `evaluate_abstention_gate()` gates out-of-corpus queries before generation (`ce_max < -3.5`, `cov_idf_top5 < 0.45`, dense fallback `< 0.675`, bypassed on explicit label matches).
   - `ContextAssembler` performs SHA-256 normalized text deduplication, strips image Markdown paths/comments/HTML tags, enforces word and token budgets, and preserves `[S1]`, `[S2]` source labels and printed pages.
   - `RAGGenerator` runs deterministic Ollama `gemma3:4b` (`TEMPERATURE: 0.0`, `SEED: 42`, `NUM_CTX: 8192`) with `VERIFIER_ENABLED: true` (`VERIFIER_MAX_REPAIRS: 1`), strict JSON repair (`parse_verifier_json`), output leak sanitization (`sanitize_answer`), and `apply_citation_guardrail()`.

---

## Technology Stack

- **Language:** Python 3.10+ (tested on Python 3.11)
- **Vector Store & Sparse Search:** ChromaDB (`>=0.5.0`), `rank-bm25` (`BM25Okapi`)
- **Embeddings & Reranker:** `sentence-transformers` (`BAAI/bge-small-en-v1.5`, `cross-encoder/ms-marco-MiniLM-L-6-v2`)
- **LLM & Vision:** Local Ollama (`gemma3:4b`; independent correctness & RAGAS judge `llama3.1:latest`)
- **Faithfulness NLI:** `cross-encoder/nli-deberta-v3-small` (`max_length=512`, softmax calibration + `pysbd` segmentation)
- **Document Processing:** PyMuPDF (`pymupdf`), PyMuPDF4LLM, Pillow
- **Testing & Evaluation:** `pytest`, [`eval_rag.py`](eval_rag.py), [`scripts/run_eval.py`](scripts/run_eval.py), [`scripts/compare_evals.py`](scripts/compare_evals.py), [`scripts/freeze_check.py`](scripts/freeze_check.py), [`scripts/nli_audit.py`](scripts/nli_audit.py), [`scripts/label_cli.py`](scripts/label_cli.py), [`eval_ragas_50.py`](eval_ragas_50.py)

---

## Installation & Setup

```bash
# 1. Start Ollama and pull local model(s)
ollama pull gemma3:4b
ollama pull llama3.1:latest   # only needed for evaluation judging / RAGAS
ollama serve

# 2. Create virtual environment and install dependencies
python -m venv .venv
.\.venv\Scripts\activate      # Windows
# source .venv/bin/activate   # Linux/macOS
pip install -r requirements.txt
```

All parameters are locked and documented in [`config.yaml`](config.yaml).

---

## CLI Usage

```bash
# 1. Parse textbook PDF(s) and optionally caption uncaptioned diagrams (>=120px) sequentially
python main.py ingest
python main.py ingest --caption-missing

# 2. Chunk into parents/children and rebuild the query-only ChromaDB index (data/chroma_v2)
python main.py index --rebuild-chroma

# 3. Standalone retrieval or end-to-end question answering (default TOP_K=5)
python main.py search "What does Figure 6.9 illustrate?" --k 5
python main.py ask "How does Q-learning differ from Sarsa?" --k 5

# 4. Latency benchmark or interactive chat
python main.py benchmark "What is dynamic programming in reinforcement learning?"
python main.py chat

# 5. Isolated reproducible evaluation harness & statistical comparison
python scripts/run_eval.py --sets v2_independent handwritten holdout_v3 --with-closed-book --work-dir evaluation/results/holdout_eval
python scripts/compare_evals.py <baseline_dir> <candidate_dir> --sets dev2
python scripts/freeze_check.py

# 6. Blind audits & Fast-30 RAGAS
python scripts/nli_audit.py sample --eval-dir evaluation/results/dev_eval
python scripts/nli_audit.py agree --eval-dir evaluation/results/dev_eval
python -m src.rag.evaluation.ragas_eval --eval-dir evaluation/results/holdout_eval --n 30 --timeout 480
```

---

## Evaluation Summary (`v2-fixes` — Strictly Per Source)

Full tables, Wilson 95% confidence intervals, chunk-count & contamination audits, `blind_holdout` `Hit@1` miss breakdown, and statistical significance tests are generated locally in `evaluation/results/evaluation_report.md` (gitignored). No pooled combined scores are reported across heterogeneous datasets.

1. **`blind_holdout` (`src=holdout_v3`, [`evaluation/testdata/blind_holdout.jsonl`](evaluation/testdata/blind_holdout.jsonl), `N=40`: `30` Answerable + `10` Unanswerable):**
   - **Answerable (`n=30`):** `Page Recall@4 = 93.33%` (`28.00/30`, Wilson `[78.7%, 98.2%]`), `Page Recall@5 / @10 = 96.67%` (`29.00/30`, `[83.3%, 99.4%]`), `Hit@1 = 66.67%` (`20/30`, `[48.8%, 80.8%]`), `Hit@3 = 90.00%` (`27/30`), `Hit@5 / @10 = 96.67%` (`29/30`), `MRR@10 = 0.7761`, `Judge Correctness = 90.00%` (`27.0/30` pts, `[74.4%, 96.5%]`; `26/30` exact) vs `Closed-Book = 63.33%` (`19.0/30`; **`RAG Gain = +26.67 pp`**), `False Refusal = 0.00%` (`0/30`), `NLI Entailed (best >=3w) = 82.35%` (`n=27`), `NLI sent+short = 79.00%` (`n=30`), `Micro NLI = 80.56%` (`58/72` ent, `1/72 = 1.39%` con).
   - **Unanswerable (`n=10`):** `Refusal Rate = 90.00%` (`9/10`, `[59.6%, 98.2%]`). Latency across `N=40`: `P50 = 13.23s`, `P95 = 27.14s`, `0` errors, `0` leaks.
2. **`independent_benchmark` (`src=v2_independent`, [`evaluation/testdata/independent_benchmark.jsonl`](evaluation/testdata/independent_benchmark.jsonl), `N=50`: `44` Answerable + `6` Unanswerable):**
   - **Answerable (`n=44`):** `Page Recall@4 / @5 = 97.73%` (`43.00/44`, `[88.2%, 99.6%]`), `Page Recall@10 = 98.86%` (`43.50/44`, `[90.0%, 99.9%]`), `Hit@1 = 88.64%` (`39/44`, `[76.0%, 95.0%]`), `Hit@3..10 = 100.00%` (`44/44`), `MRR@10 = 0.9356`, `Judge Correctness = 85.23%` (`37.5/44` pts, `[72.0%, 92.8%]`; `31/44` exact, `0/44` wrong) vs `Closed-Book = 69.32%` (`30.5/44`; **`RAG Gain = +15.91 pp`**), `Answer Token Recall = 0.4868` (`+0.0585` vs `v1`, `p_boot = 0.0020`), `False Refusal = 2.27%` (`1/44`), `NLI Entailed (best >=3w) = 77.17%`, `NLI sent+short = 74.29%` (`+13.08 pp` vs raw `v1`, `p_boot = 0.020`), `Answers >= 1 Contradiction = 2.27%` (`1/44`; `Micro Con = 1/254 = 0.39%`). Latency: `P50 = 16.96s`, `P95 = 52.33s`.
   - **Unanswerable (`n=6`):** `4/6` (`66.67%`, `[30.0%, 90.3%]`).
3. **`dev_tuning` (`src=dev2`, [`evaluation/testdata/dev_tuning.jsonl`](evaluation/testdata/dev_tuning.jsonl), `N=60`: `45` Answerable + `15` Unanswerable):**
   - **Answerable (`n=45`):** `Page Recall@4 = 97.78%` (`44.00/45`, `[88.4%, 99.6%]`), `Page Recall@5 / @10 = 100.00%` (`45.00/45`), `Hit@1 = 84.44%` (`38/45`, `[71.2%, 92.3%]`), `Hit@5 / @10 = 100.00%` (`45/45`), `MRR@10 = 0.9081`, `Judge Correctness = 90.00%` (`40.5/45` pts, `[77.9%, 95.8%]`; `36/45` exact), `Closed-Book = 73.33%` (`33.0/45`), `Answer Token Recall = 0.7237` (`+0.1699`, `p_sign = 0.0021`), `False Refusal = 0.00%` (`0/45`), `NLI Entailed (best / sent+short) = 75.97% / 73.19%` (`+24.33 pp`, `p_sign = 0.0059`), `Micro NLI = 69.81%` (`74/106` ent, `6/106 = 5.66%` con).
   - **Unanswerable (`n=15`):** `14/15` (`93.33%`, `[70.2%, 98.8%]`, `+6/15` vs `step0`, `p_sign = 0.0312`). Latency (`N=60`): `P50 = 13.99s`, `P95 = 29.00s`.
4. **`unanswerable_stress` (`src=handwritten`, [`evaluation/testdata/unanswerable_stress.jsonl`](evaluation/testdata/unanswerable_stress.jsonl), `N=20`):**
   - `Unanswerable Refusal Rate = 85.00%` (`17/20`, `[64.0%, 94.8%]`; `+30.00 pp` over `v1`, `p_boot = 0.0350`, exact McNemar `p = 0.0703`), `Latency P50 = 2.43s` (`17/20` gated with `0` LLM calls).
5. **`regression_50` (`dev-seen`, [`evaluation/testdata/regression_50.jsonl`](evaluation/testdata/regression_50.jsonl), `N=50`: `45` Answerable + `5` Unanswerable; `19/50` `rg-*` IDs used during development):**
   - Matches or beats `fr1.md` on `Hit@1 = 95.56%` (`43/45`), `Hit@10 = 100.00%` (`45/45`), `Page Recall@4 = 95.56%` (`43.00/45`), `Page Recall@10 = 98.52%` (`44.33/45`), `Parent Recall@4 / @10 = 91.32% / 94.60%`, `MRR@4 / @10 = 96.67% / 96.94%`, `Judge Correctness = 90.00%` (`40.5/45` pts; `36/45` exact), `Macro NLI Ent = 72.38%` (`Micro = 157/222 = 70.72%`, `Con = 7/222 = 3.15%`), `False Refusal = 0.00%` (`0/45`), `Unans Refusal = 100.00%` (`5/5`), while trailing slightly on `Macro NLI Con` (`3.14%` vs `2.74%`). Latency (`N=50`): `P50 = 16.85s`, `P95 = 33.78s`.
6. **Clean Fast-Subset RAGAS (`llama3.1:latest` judge, `N=15` stratified per source):**
   - `holdout_v3` (`13/15` complete): `Faith = 0.9556`, `Rel = 0.8234`, `CP = 0.8126`, `CR = 0.9910 (n=13)`, `AC = 0.6061`.
   - `v2_independent` (`13/15` complete): `Faith = 0.8822 (n=14)`, `Rel = 0.8503`, `CP = 0.9055`, `CR = 0.9327 (n=13)`, `AC = 0.5473`.
   - `dev2` (`13/15` complete): `Faith = 0.8167 (n=13)`, `Rel = 0.8212`, `CP = 0.8700`, `CR = 0.9289`, `AC = 0.5994`.

### Known Limitations
- **Near-domain unanswerable slips:** `unanswerable_stress` (`3/20`), `independent_benchmark` (`2/6`), `blind_holdout` (`1/10`), and `dev_tuning` (`1/15`) occasionally pass the retrieval-confidence gate on overlapping RL vocabulary.
- **Single-page `image` sensitivity & 4B visual comprehension:** `6/10` `blind_holdout` `Hit@1` misses occur on single-page `image` questions (`Hit@1 = 12/18 = 66.7%`, though `Page Recall@5 = 96.67%` drives `90.00%` judge accuracy).
- **Local RAGAS timeouts & `regression_50` RAGAS:** `2/15` `dev_tuning` and `4/30` `holdout_eval` Fast items timed out at `420s`/`480s`, and 50-Q RAGAS was not re-run on `regression_50` (`dev-seen`).

---

## Project Structure

```
rag/
├── config.yaml                       # Locked v2-fixes production configuration
├── main.py                           # Unified CLI entry point
├── eval_rag.py                       # Reproducible evaluation harness (per-source NLI + LLM judge)
├── eval_ragas_50.py                  # Canonical calibrated NLI + uncapped retrieval helper & 50-Q runner
├── README.md                         # System overview, setup, evaluation summary, and CLI usage
├── requirements.txt                  # Python dependencies
├── pytest.ini                        # Pytest configuration
├── evaluation/
│   ├── results/                      # Local-only evaluation report & run outputs (gitignored)
│   └── testdata/
│       ├── blind_holdout.jsonl       # 40-Q blind page-disjoint holdout (30 ans + 10 unans)
│       ├── dev_fast_ids.json         # Stratified 30-Q subset IDs for fast dev checks
│       ├── dev_legacy.jsonl          # Preserved 48-Q legacy dev set
│       ├── dev_tuning.jsonl          # 60-Q held-out tuning set (45 ans + 15 unans)
│       ├── independent_benchmark.jsonl # 50-Q independent benchmark (44 ans + 6 unans)
│       ├── regression_50.jsonl       # 50-Q dev-seen regression benchmark
│       └── unanswerable_stress.jsonl # 20 verified near-domain unanswerables
├── scripts/                          # Active eval runner, paired comparator, freeze check, NLI audit & label CLI
├── data/
│   ├── pdf/                          # Source textbook PDF
│   ├── extracted/                    # Clean math-repaired extracted JSON (0 \ufffd)
│   ├── images/                       # Extracted textbook figure PNGs (242 files)
│   ├── formulas/                     # Cropped textbook equation PNGs (276 files)
│   ├── captions.json                 # Vision-generated figure captions
│   ├── chunks.jsonl                  # Child chunks (1,333 chunks)
│   ├── parents.json                  # Parent sections (258 parents)
│   └── chroma_v2/                    # Active query-only BGE ChromaDB index (1,333 chunks)
├── src/rag/                          # Modular RAG package
└── tests/                            # Automated Pytest suite (178 unit + 23 integration tests)
```

---

## Testing

```bash
pytest -m "not integration" -q
```
