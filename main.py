"""
main.py — Production Command Line Interface for the Modular Textbook RAG System.

Usage:
  python main.py ingest [--force]
  python main.py index [--rebuild-chroma] [--chroma-path PATH] [--chroma-only]
  python main.py search "<query>" [--k 5]
  python main.py ask "<question>" [--k 5]
  python main.py benchmark ["<query>"]
  python main.py chat
  python main.py evaluate --benchmark PATH [--k 5]
  python main.py ragas [--testset evaluation/testdata/regression_50.jsonl] [--k 5] [--skip-ragas] [--dry-run]
"""

from __future__ import annotations

import argparse
import cmd
import json
from pathlib import Path
import sys
import time

# Ensure project root in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.rag.config import load_config
from src.rag.embeddings.model import get_embeddings
from src.rag.evaluation.retrieval_metrics import (
    compute_retrieval_metrics,
    evaluate_chunk,
)
from src.rag.generation.generator import (
    build_llm,
    detect_scope,
    format_context,
    format_sources,
    rewrite_query,
)
from src.rag.generation.prompts import ANSWER_PROMPT
from src.rag.indexing.vector_store import rebuild_chroma
from src.rag.ingestion.loader import caption_missing_figures, process_pdf
from src.rag.pipeline import RAGPipeline
from src.rag.retrieval.dense import DenseRetriever


def cli_ingest(args):
    """Parse textbook PDFs to structured Markdown, formulas, and figures."""
    config = load_config()
    pdf_dir = config.paths.pdf_dir
    cache_path = config.paths.captions

    if getattr(args, "caption_missing", False):
        from langchain_ollama import ChatOllama
        cap_llm = ChatOllama(
            model=config["LLM_MODEL"],
            temperature=0.1,
            num_ctx=config.get("CAPTION_NUM_CTX", 2048),
            base_url=config.get("OLLAMA_HOST", "http://localhost:11434"),
        )
        min_h = config.get("CAPTION_MIN_HEIGHT", 120)
        caption_missing_figures(config, cap_llm, min_height=min_h)
        return

    pdfs = sorted(pdf_dir.glob("*.pdf"))
    if not pdfs:
        print(f"No PDFs found in {pdf_dir}.")
        return

    llm = None
    if config.get("CAPTION_FIGURES", False):
        llm = build_llm(config)

    print(f"Found {len(pdfs)} PDF(s) to process.")
    for pdf_path in pdfs:
        process_pdf(pdf_path, config, llm=llm, cache_path=cache_path, force=args.force)
    print("\nIngestion complete.")


def _load_chunks_jsonl(chunks_path: Path) -> list[dict]:
    """Load child chunk dicts from a JSONL file without modifying disk state."""
    chunks = []
    with open(chunks_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                chunks.append(json.loads(line))
    return chunks


def cli_index(args):
    """Build structure-based parent and child chunks and index into ChromaDB."""
    config = load_config()
    extracted_dir = config.paths.extracted_dir
    chunks_path = config.paths.chunks
    parents_path = config.paths.parents
    chroma_path_override = getattr(args, "chroma_path", None)
    chroma_path = Path(chroma_path_override) if chroma_path_override else config.paths.chroma
    chroma_only = bool(getattr(args, "chroma_only", False))

    if chroma_only:
        if not chunks_path.exists():
            raise FileNotFoundError(
                f"Chunks file not found at {chunks_path}. Run `python main.py index` first."
            )
        all_chunks = _load_chunks_jsonl(chunks_path)
        print(f"\nLoaded {len(all_chunks)} existing chunks from {chunks_path} (--chroma-only).")
        embeddings = get_embeddings(config)
        rebuild_chroma(all_chunks, embeddings, chroma_path, config.get("EMBEDDING_MODEL"))
        return

    from src.rag.chunking.parent_child import build_parents, parse_sections
    from src.rag.chunking.strategies import (
        assign_formula_chunks,
        build_figure_chunks,
        build_formula_chunks,
        build_table_chunks,
        build_text_chunks,
        check_xrefs,
    )

    extracted_files = sorted(extracted_dir.glob("*.json"))
    if not extracted_files:
        print(f"No extracted JSON files found in {extracted_dir}. Run `python main.py ingest` first.")
        return

    all_chunks = []
    all_parents = []
    global_chunk_idx = [0]

    for efile in extracted_files:
        with open(efile, "r", encoding="utf-8") as f:
            data = json.load(f)

        slug = data["slug"]
        chapters = data["chapters"]
        figures_data = data.get("figures", [])
        formulas_data = data.get("formulas", [])

        print(f"\nChunking: {slug}")
        page_parts = []
        for pg in data["pages"]:
            pg_text = pg["text"]
            marker = f"<!--page:{pg['page_no']}:pdf{pg['page_idx']}-->"
            if not pg_text.startswith("<!--page:"):
                page_parts.append(marker + "\n" + pg_text)
            else:
                page_parts.append(pg_text)
        full_text = "\n\n".join(page_parts)

        sections = parse_sections(full_text)
        parents = build_parents(sections, chapters, slug, config)
        all_parents.extend(parents)
        formula_assignments = assign_formula_chunks(parents, formulas_data, slug=slug)

        for parent in parents:
            p_text = parent["text"]
            t_chunks, t_skips = build_table_chunks(p_text, parent, global_chunk_idx, slug, config)
            f_chunks, f_skips = build_figure_chunks(p_text, parent, global_chunk_idx, slug, figures_data)
            fo_chunks = build_formula_chunks(
                parent,
                global_chunk_idx,
                slug,
                formulas_data,
                p_text,
                assigned_formulas=formula_assignments.get(parent["parent_id"], []),
            )
            txt_chunks = build_text_chunks(p_text, parent, global_chunk_idx, slug, config, t_skips + f_skips)

            all_chunks.extend(t_chunks)
            all_chunks.extend(f_chunks)
            all_chunks.extend(fo_chunks)
            all_chunks.extend(txt_chunks)

    # Save chunks & parents
    chunks_path.parent.mkdir(parents=True, exist_ok=True)
    with open(chunks_path, "w", encoding="utf-8") as f:
        for c in all_chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")

    with open(parents_path, "w", encoding="utf-8") as f:
        json.dump(all_parents, f, ensure_ascii=False, indent=2)

    print(f"\nGenerated {len(all_chunks)} child chunks and {len(all_parents)} parent sections.")
    found_xrefs, resolved_xrefs, _ = check_xrefs(all_chunks)
    print(f"Xref check: {resolved_xrefs}/{found_xrefs} resolved.")

    if args.rebuild_chroma:
        embeddings = get_embeddings(config)
        rebuild_chroma(all_chunks, embeddings, chroma_path, config.get("EMBEDDING_MODEL"))
    else:
        print("ChromaDB index preserved. Use `--rebuild-chroma` to rebuild vectors.")


def cli_search(args):
    """Execute standalone retrieval query using the configured mode."""
    config = load_config()
    retrieval_mode = config.get("RETRIEVAL_MODE", "hybrid")
    retriever = DenseRetriever(config)
    results = retriever.retrieve(args.query, k=args.k)

    print(f"\n=== Top {len(results)} {str(retrieval_mode).title()} Results for: '{args.query}' ===")
    for i, r in enumerate(results, 1):
        chunk = r.get("chunk", {})
        meta = {
            **(chunk if isinstance(chunk, dict) else {}),
            **(chunk.get("metadata", {}) if isinstance(chunk, dict) and isinstance(chunk.get("metadata"), dict) else {}),
            **(r.get("metadata", {}) if isinstance(r.get("metadata"), dict) else {}),
            **r,
        }
        item_id = r.get("chunk_id") or r.get("parent_id") or meta.get("chunk_id") or meta.get("parent_id")
        print(f"\n[{i}] {item_id} | Type: {meta.get('chunk_type', 'parent')} | Ch: {meta.get('chapter_no')} | Pages: {meta.get('min_page_no')}-{meta.get('max_page_no')}")
        print(f"    {r.get('text', '')[:300]}...")


def cli_ask(args):
    """Execute end-to-end question answering pipeline."""
    config = load_config()
    pipeline = RAGPipeline(config, k=args.k)
    print(f"\nQuerying: '{args.question}' (k={args.k})")
    res = pipeline.query(args.question, k=args.k)

    print("\n" + "=" * 60)
    print("ANSWER:")
    print("=" * 60)
    print(res["answer"])
    print("\n" + "=" * 60)
    print("CITATIONS & SOURCES:")
    print("=" * 60)
    print(res["sources_text"])
    print(f"\nLatency: Retrieval={res['retrieval_latency_ms']}ms | Generation={res['generation_latency_ms']}ms | Total={res['total_latency_ms']}ms")


def cli_benchmark(args):
    """Benchmark end-to-end retrieval and generation latency."""
    config = load_config()
    retriever = DenseRetriever(config)
    llm = build_llm(config)

    query = args.query or "What is dynamic programming in reinforcement learning?"
    print(f"\nBenchmarking query: '{query}'")

    t0 = time.perf_counter()
    results = retriever.retrieve(query, k=config.get("TOP_K", 5))
    t1 = time.perf_counter()

    context, sources = format_context(results)
    tpl = config.get("ANSWER_PROMPT", ANSWER_PROMPT)
    prompt = tpl.format(context=context, question=query)

    from langchain_core.messages import HumanMessage
    t2 = time.perf_counter()
    resp = llm.invoke([HumanMessage(content=prompt)])
    t3 = time.perf_counter()

    print(f"Retrieval latency: {t1 - t0:.3f}s")
    print(f"Generation latency: {t3 - t2:.3f}s")
    print(f"Total pipeline latency: {t3 - t0:.3f}s")
    print("\nAnswer preview:\n", resp.content[:400], "...\n")


class ChatREPL(cmd.Cmd):
    prompt = "\nUser > "
    intro = "\n================ RAG Interactive Chat ================\nType your question, or 'exit' / 'quit' to end.\n"

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.retriever = DenseRetriever(config)
        self.llm = build_llm(config)
        self.history = []

    def default(self, line):
        query = line.strip()
        if not query:
            return
        if query.lower() in {"exit", "quit"}:
            return True

        ch, pg = detect_scope(query)
        rewritten = rewrite_query(self.llm, self.history, query)
        results = self.retriever.retrieve(rewritten, chapter_no=ch, page_no=pg)

        context, source_records = format_context(results)
        tpl = self.config.get("ANSWER_PROMPT", ANSWER_PROMPT)
        prompt = tpl.format(context=context, question=rewritten)

        from langchain_core.messages import HumanMessage
        print("\nAssistant > ", end="", flush=True)
        response = self.llm.invoke([HumanMessage(content=prompt)])
        answer = response.content.strip()
        print(answer)

        print(format_sources(source_records))
        self.history.append((query, answer))


def cli_chat(args):
    """Start interactive conversational REPL."""
    config = load_config()
    ChatREPL(config).cmdloop()


def cli_evaluate(args):
    """Evaluate retrieval against a benchmark's gold evidence locations."""
    config = load_config()
    retriever = DenseRetriever(config)
    retrieval_mode = config.get("RETRIEVAL_MODE", "hybrid")

    benchmark_path = Path(args.benchmark)
    output_path = Path(args.output)

    if not benchmark_path.exists():
        print(f"Benchmark file not found: {benchmark_path}")
        return

    with open(benchmark_path, "r", encoding="utf-8") as file:
        questions = json.load(file)

    if not isinstance(questions, list) or not questions:
        print("Benchmark must contain a non-empty JSON list of questions.")
        return

    print(f"\nEvaluating {len(questions)} questions")
    print(f"Retrieval strategy: {retrieval_mode} | K: {args.k}\n")

    evaluated_questions = []
    latencies: list = []

    for index, question in enumerate(questions, start=1):
        query = question.get("question", "").strip()
        if not query:
            continue

        t0 = time.perf_counter()
        results = retriever.retrieve(query, k=args.k)
        latencies.append(time.perf_counter() - t0)

        judged_results = []
        for rank, result in enumerate(results[:args.k], start=1):
            label, reason = evaluate_chunk(question, result)
            chunk = result.get("chunk", result)
            metadata = chunk.get("metadata", {}) if isinstance(chunk, dict) else {}
            meta = {**chunk, **metadata} if isinstance(chunk, dict) else metadata

            judged_results.append({
                "rank": rank,
                "chunk_id": result.get("chunk_id") or chunk.get("chunk_id"),
                "parent_id": result.get("parent_id") or chunk.get("parent_id"),
                "chapter_no": meta.get("chapter_no"),
                "section_no": meta.get("section_no"),
                "section_title": meta.get("section_title"),
                "min_page_no": meta.get("min_page_no"),
                "max_page_no": meta.get("max_page_no"),
                "relevance_label": label,
                "reason": reason,
            })

        evaluated_questions.append({
            **question,
            "retrieved": judged_results,
        })

        first_relevant = next(
            (item for item in judged_results if item["relevance_label"] in {"highly_relevant", "relevant"}),
            None,
        )
        status = f"{first_relevant['relevance_label']} at rank {first_relevant['rank']}" if first_relevant else "NO STRICT MATCH"
        print(f"[{index:02d}/{len(questions)}] {question.get('question_id', 'N/A')} | {status}")

    overall = compute_retrieval_metrics(evaluated_questions, mode=args.relevance, k=args.k)
    avg_latency = sum(latencies) / len(latencies) if latencies else 0.0

    report = {
        "benchmark_file": str(benchmark_path),
        "retrieval_mode": config.get("RETRIEVAL_MODE", "hybrid"),
        "k": args.k,
        "relevance_mode": args.relevance,
        "total_questions": len(evaluated_questions),
        "avg_latency_seconds": round(avg_latency, 4),
        "metrics": overall,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 50)
    print(f"OVERALL {str(retrieval_mode).upper()} RETRIEVAL METRICS (K={args.k}):")
    print("=" * 50)
    for metric, value in overall.items():
        print(f"  {metric:<20}: {value}")
    print(f"  Average Latency     : {avg_latency*1000:.2f} ms")
    print(f"\nDetailed report saved to: {output_path}")


def cli_ragas(args):
    """Run local 50-question evaluation (Retrieval, Generation, Hallucination, RAGAS)."""
    from eval_ragas_50 import main as eval_ragas_50_main

    argv = [
        "eval_ragas_50.py",
        "--testset", args.testset,
        "--work-dir", args.output,
        "--report", args.report,
        "--k", str(args.k),
        "--batch-size", str(args.batch_size),
        "--timeout", str(args.timeout),
        "--max-workers", str(args.max_workers),
        "--ragas-llm", args.ragas_llm,
        "--stage", args.stage,
    ]
    if args.max_samples is not None:
        argv.extend(["--max-samples", str(args.max_samples)])
    if args.reuse_gemma_ragas:
        argv.append("--reuse-gemma-ragas")
    if args.skip_ragas:
        argv.append("--skip-ragas")
    if args.dry_run:
        argv.append("--dry-run")
    if args.force:
        argv.append("--force")

    old_argv = sys.argv
    try:
        sys.argv = argv
        eval_ragas_50_main()
    finally:
        sys.argv = old_argv


def main():
    parser = argparse.ArgumentParser(description="Modular Textbook RAG Production CLI")
    subparsers = parser.add_subparsers(dest="command", required=True)

    # Ingest
    p_ingest = subparsers.add_parser("ingest", help="Parse PDFs to structured Markdown, formulas, figures")
    p_ingest.add_argument("--force", action="store_true", help="Force re-ingestion")
    p_ingest.add_argument("--caption-missing", action="store_true", help="Sequentially caption uncaptioned diagrams in extracted JSON")
    p_ingest.set_defaults(func=cli_ingest)

    # Index
    p_index = subparsers.add_parser("index", help="Build parent and child chunks and index into ChromaDB")
    p_index.add_argument("--rebuild-chroma", action="store_true", help="Rebuild ChromaDB collection")
    p_index.add_argument(
        "--chroma-path",
        type=str,
        default=None,
        help="Override output ChromaDB directory (defaults to PATHS.chroma)",
    )
    p_index.add_argument(
        "--chroma-only",
        action="store_true",
        help="Load existing chunks.jsonl and rebuild ChromaDB without overwriting chunks.jsonl/parents.json",
    )
    p_index.set_defaults(func=cli_index)

    # Search
    p_search = subparsers.add_parser("search", help="Execute standalone retrieval query")
    p_search.add_argument("query", type=str, help="Question to search")
    p_search.add_argument("--k", type=int, default=5, help="Top-K parent sections")
    p_search.set_defaults(func=cli_search)

    # Ask
    p_ask = subparsers.add_parser("ask", help="End-to-end RAG question answering")
    p_ask.add_argument("question", type=str, help="Question to answer")
    p_ask.add_argument("--k", type=int, default=5, help="Top-K context passages")
    p_ask.set_defaults(func=cli_ask)

    # Benchmark
    p_bench = subparsers.add_parser("benchmark", help="Measure retrieval and generation latency")
    p_bench.add_argument("query", nargs="?", type=str, default=None, help="Query string")
    p_bench.set_defaults(func=cli_benchmark)

    # Chat
    p_chat = subparsers.add_parser("chat", help="Start interactive conversational REPL")
    p_chat.set_defaults(func=cli_chat)

    # Evaluate
    p_eval = subparsers.add_parser("evaluate", help="Evaluate retrieval against benchmark JSON dataset")
    p_eval.add_argument("--benchmark", type=str, required=True, help="Path to benchmark JSON")
    p_eval.add_argument("--output", type=str, default="evaluation/results/evaluation_results.json", help="Path to save evaluation results")
    p_eval.add_argument("--k", type=int, default=5, help="Number of retrieved results to evaluate")
    p_eval.add_argument("--relevance", choices=["strict", "lenient"], default="strict", help="Relevance judgment mode")
    p_eval.set_defaults(func=cli_evaluate)

    # RAGAS
    p_ragas = subparsers.add_parser("ragas", help="Run 50-question evaluation (Retrieval, Generation, RAGAS)")
    p_ragas.add_argument("--testset", type=str, default="evaluation/testdata/regression_50.jsonl", help="Path to benchmark JSONL")
    p_ragas.add_argument("--output", type=str, default="evaluation/results/regression_eval", help="Checkpoint output directory")
    p_ragas.add_argument("--report", type=str, default="evaluation/results/regression_eval/report.md", help="Path to write metrics report")
    p_ragas.add_argument("--k", type=int, default=5, help="Top-K context passages")
    p_ragas.add_argument("--max-samples", type=int, default=None, help="Limit to first N questions")
    p_ragas.add_argument("--batch-size", type=int, default=5, help="RAGAS batch size")
    p_ragas.add_argument("--timeout", type=int, default=300, help="Per-metric RAGAS timeout in seconds")
    p_ragas.add_argument("--max-workers", type=int, default=2, help="Concurrent RAGAS worker threads")
    p_ragas.add_argument("--ragas-llm", type=str, default="llama3.1:latest", help="External judge model for RAGAS")
    p_ragas.add_argument("--reuse-gemma-ragas", action="store_true", help="Reuse v1 gemma3:4b RAGAS scores")
    p_ragas.add_argument("--skip-ragas", action="store_true", help="Skip Stage 4 RAGAS LLM loop")
    p_ragas.add_argument("--dry-run", action="store_true", help="Validate benchmark without running evaluation")
    p_ragas.add_argument("--force", action="store_true", help="Clear cached stage checkpoints")
    p_ragas.add_argument("--stage", choices=["all", "rag", "judge", "metrics", "ragas", "report"], default="all")
    p_ragas.set_defaults(func=cli_ragas)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
