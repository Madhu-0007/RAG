"""
eval_rag.py - evaluate-only harness for TextbookRAG. Zero cost, fully local, does NOT change your RAG.

Setup:  pip install ollama sentence-transformers numpy   &&   ollama pull qwen2.5:7b
Order:  python eval_rag.py gen --n 60   # synthetic questions -> testset.jsonl  (ALSO write handwritten.jsonl)
        python eval_rag.py answer       # run your RAG + closed-book baseline once, cache -> answers.jsonl
        python eval_rag.py judge        # local judge (different model family) -> judgments.jsonl
        python eval_rag.py score        # all metrics + 95% bootstrap CIs -> results.json
        python eval_rag.py humancheck   # 20 blind rows -> human_check.csv ; fill the 'human' column (0/1/2)
        python eval_rag.py agree        # judge-vs-human agreement (accuracy + Cohen's kappa)
Every step caches to disk and resumes if interrupted. Do not edit the test files after `answer` starts.

handwritten.jsonl, one JSON per line (gold_pages = textbook page(s) holding the answer):
  {"q": "...", "ref": "short correct answer", "gold_pages": [57], "type": "text"}
  types: text | table | image | crossref (gold_pages = ALL required pages) | unanswerable (ref null, gold_pages [])
"""
import argparse, csv, gc, hashlib, json, math, os, random, re, sys, time, urllib.request
from collections import Counter, defaultdict

if not (len(sys.argv) > 1 and sys.argv[1] == "score"):
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import ollama

RAG_LLM = "gemma3:4b"      # model your RAG answers with (used here only for the closed-book baseline)
EVAL_MODEL = "llama3.1:latest"   # question writer + judge: deliberately a DIFFERENT family from RAG_LLM
NLI_MODEL = "cross-encoder/nli-deberta-v3-small"   # faithfulness checker (an NLI model, not an LLM)
KS = [1, 3, 4, 5, 10]
SEED = 42
MIN_WORDS = {"text": 80, "table": 10, "image": 10}


# ======================= 1. ADAPTERS: wire these to your code =======================
_parents_cache = None
_retriever = None
_pipeline = None

def all_chunks():
    """One dict per PARENT chunk: {parent_id, type: 'text'|'table'|'image', pages: [int], text}"""
    global _parents_cache
    if _parents_cache is None:
        with open("data/parents.json", "r", encoding="utf-8") as f:
            raw_parents = json.load(f)

        parent_types = {}
        if os.path.exists("data/chunks.jsonl"):
            with open("data/chunks.jsonl", "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        c = json.loads(line)
                        pid = c.get("parent_id")
                        ctype = c.get("chunk_type")
                        if pid and ctype:
                            parent_types.setdefault(pid, set()).add(ctype)

        result = []
        for p in raw_parents:
            pid = p["parent_id"]
            ctypes = parent_types.get(pid, set())
            if "table" in ctypes or "|---|" in p.get("text", ""):
                chunk_type = "table"
            elif "figure" in ctypes or "![" in p.get("text", ""):
                chunk_type = "image"
            else:
                chunk_type = "text"

            min_p = p.get("min_page_no") or p.get("page_start") or 1
            max_p = p.get("max_page_no") or p.get("page_end") or min_p
            pages = list(range(int(min_p), int(max_p) + 1))
            result.append({
                "parent_id": pid,
                "type": chunk_type,
                "pages": pages,
                "text": p["text"]
            })
        _parents_cache = result
    return _parents_cache

def retrieve(query, k=10):
    """Top-k ranked parent chunks, best first: [{parent_id, pages: [int], text}], uncapped by word budget."""
    global _retriever
    if _retriever is None:
        if _pipeline is not None and getattr(_pipeline, "retriever", None) is not None:
            _retriever = _pipeline.retriever
        else:
            from src.rag.retrieval.dense import DenseRetriever
            from src.rag.config import load_config
            _retriever = DenseRetriever(load_config())
    from eval_ragas_50 import retrieve_uncapped_k
    from src.rag.generation.generator import detect_scope

    ch, pg = detect_scope(query)
    results = retrieve_uncapped_k(_retriever, query, k=k, chapter_no=ch, page_no=pg)
    out = []
    for r in results:
        min_p = r.get("min_page_no") or r.get("page_start") or 1
        max_p = r.get("max_page_no") or r.get("page_end") or min_p
        out.append({
            "parent_id": r["parent_id"],
            "pages": list(range(int(min_p), int(max_p) + 1)),
            "text": r["text"]
        })
    return out


def _get_pipeline():
    global _pipeline, _retriever
    if _pipeline is None:
        try:
            import torch
            torch.set_num_threads(1)
        except Exception:
            pass
        from src.rag.pipeline import RAGPipeline
        from src.rag.config import load_config
        _pipeline = RAGPipeline(load_config(), retriever=_retriever)
        _retriever = _pipeline.retriever
    return _pipeline


def _answer_with_status(query, max_retries=2):
    """Run full RAG with bounded retries on transient llm_error/RuntimeError. Return (answer, contexts, status, error)."""
    pipeline = _get_pipeline()
    last_res = {"answer": "", "sources": [], "status": "llm_error", "error": "not run"}
    for attempt in range(1, max_retries + 2):
        gc.collect()
        try:
            res = pipeline.query(query)
            last_res = res
            if res.get("status") != "llm_error" or attempt > max_retries:
                break
            time.sleep(3 * attempt)
        except RuntimeError as exc:
            last_res = {"answer": "", "sources": [], "status": "llm_error", "error": str(exc)[:300]}
            gc.collect()
            if attempt > max_retries:
                break
            time.sleep(2 * attempt)
    answer_text = last_res.get("answer", "")
    sources = last_res.get("sources", [])
    if sources:
        contexts = [s["text"] for s in sources]
    elif last_res.get("context"):
        contexts = [last_res["context"]]
    else:
        contexts = []
    return answer_text, contexts, last_res.get("status", "success"), last_res.get("error")


def answer(query):
    """Run your full RAG unchanged. Return (answer_text, [context strings actually given to the LLM])."""
    answer_text, contexts, status, err = _answer_with_status(query)
    if status == "llm_error":
        raise RuntimeError(f"LLM generation error: {err}")
    return answer_text, contexts
# ====================================================================================

GEN_PROMPT = """You are writing exam questions for a student using a textbook.
Write ONE self-contained question answerable ONLY from the excerpt below, plus a short correct answer (max 25 words).
Rules: use your own wording (do not copy phrases from the excerpt); never say "the excerpt", "the passage" or "the text".
{hint}
Excerpt:
{ctx}
Return JSON: {{"question": "...", "answer": "..."}}"""
HINT = {"table": "Ask for a specific value, or a comparison between rows/columns, from the table.",
        "image": "Ask something answerable from the figure description (what it shows, labels, trend)."}
BAD_Q = re.compile(r"\b(excerpt|passage|the text|this section|given text)\b", re.I)
DEICTIC = re.compile(r"\b(?:this|that|the)\s+(?:second\s+|first\s+|above\s+|following\s+)?(?:figure|table|diagram|equation|excerpt|passage|section)\b", re.I)

JUDGE_PROMPT = """You are a strict grader of factual agreement.
Question: {q}
Reference answer (ground truth): {ref}
Candidate answer: {a}
Judge ONLY whether the candidate states the reference's key fact(s). Ignore style and length; extra correct detail is fine.
2 = key fact(s) present, nothing contradictory
1 = partially correct (some key facts missing)
0 = wrong, contradicts the reference, or does not answer
Return JSON: {{"reason": "<=20 words", "score": 0 or 1 or 2}}"""

# adjust to the refusal wording of YOUR rag prompt
REFUSE_RE = re.compile(r"(couldn'?t find this in the textbook|could not find this in the textbook|"
                       r"not (found|available|mentioned|provided|covered|contain)|cannot (find|answer)|can't (find|answer)|"
                       r"no (relevant )?information|(does not|doesn't) (contain|mention|provide|cover))", re.I)
STOP = set("a an the of and or to in on for with is are was were be by as at it its this that these those from which than then into can".split())


# ------------------------------------ helpers ------------------------------------
def read_jsonl(p):
    return [json.loads(l) for l in open(p, encoding="utf-8")] if os.path.exists(p) else []

def _unload_ollama(model, host="http://localhost:11434"):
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


def append_jsonl(p, row):
    with open(p, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")

def llm_json(prompt, tries=3):
    for _ in range(tries):
        try:
            r = ollama.chat(model=EVAL_MODEL, messages=[{"role": "user", "content": prompt}],
                            format="json", options={"temperature": 0, "seed": SEED})
            return json.loads(r["message"]["content"])
        except Exception:
            pass
    return None

def ngrams(text, n=5):
    w = re.findall(r"[a-z0-9]+", text.lower())
    return {tuple(w[i:i + n]) for i in range(len(w) - n + 1)}

def toks(s):
    return {w for w in re.findall(r"[a-z0-9]+", s.lower()) if w not in STOP}

def lex_recall(ref, texts):
    r = toks(ref)
    return len(r & toks(" ".join(texts))) / len(r) if r else 0.0

def ci(xs, B=2000):
    xs = np.asarray(xs, float)
    if len(xs) == 0:
        return None
    means = np.random.default_rng(SEED).choice(xs, size=(B, len(xs))).mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {"mean": round(float(xs.mean()), 3), "ci95": [round(float(lo), 3), round(float(hi), 3)], "n": len(xs)}


def wilson_ci(k, n, z=1.959963984540054):
    if n <= 0:
        return [0.0, 0.0]
    p = k / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * n)) / n)) / denom
    return [round(max(0.0, center - half), 3), round(min(1.0, center + half), 3)]

def validate_unique_ids(rows, label="records"):
    seen = set()
    dups = []
    for row in rows:
        rid = row.get("id")
        if not rid:
            raise ValueError(f"Missing or empty 'id' in {label}")
        if rid in seen and rid not in dups:
            dups.append(rid)
        seen.add(rid)
    if dups:
        raise ValueError(f"Duplicate IDs detected in {label}: {dups}")
    return rows


def assign_benchmark_ids(rows):
    """Assign deterministic unique IDs while preserving non-colliding md5(q)[:8] hashes."""
    out = [dict(r) for r in rows]
    explicit_ids = [str(r["id"]).strip() for r in out if r.get("id") is not None]
    if any(not eid for eid in explicit_ids):
        raise ValueError("Benchmark row has an empty explicit 'id'")
    dup_explicit = [k for k, v in Counter(explicit_ids).items() if v > 1]
    if dup_explicit:
        raise ValueError(f"Duplicate explicit benchmark IDs detected: {dup_explicit}")

    used = set(explicit_ids)
    base_counts = Counter(
        hashlib.md5(r["q"].encode("utf-8")).hexdigest()[:8]
        for r in out
        if r.get("id") is None
    )
    for r in out:
        if r.get("id") is not None:
            r["id"] = str(r["id"]).strip()
        else:
            base = hashlib.md5(r["q"].encode("utf-8")).hexdigest()[:8]
            if base_counts[base] == 1 and base not in used:
                r["id"] = base
            else:
                fp = json.dumps(
                    {
                        "q": r.get("q", ""),
                        "type": r.get("type", ""),
                        "gold_pages": sorted(r.get("gold_pages") or []),
                        "ref": r.get("ref", ""),
                        "src": r.get("src", ""),
                    },
                    sort_keys=True,
                    ensure_ascii=False,
                )
                suffix = hashlib.md5(fp.encode("utf-8")).hexdigest()[:4]
                candidate = f"{base}_{suffix}"
                if candidate in used:
                    raise ValueError(f"Duplicate benchmark ID detected after disambiguation: {candidate!r}")
                r["id"] = candidate
            used.add(r["id"])
        r.setdefault("gold_pages", [])
        r["answerable"] = r["type"] != "unanswerable"
    return validate_unique_ids(out, "benchmark")


def load_testset(
    testset_path="evaluation/testdata/dev_legacy.jsonl",
    handwritten_path="evaluation/testdata/unanswerable_stress.jsonl",
    v2_path=None,
    dev2_path=None,
    holdout_path=None,
    sets=None,
):
    rows = [dict({"src": "dev"}, **r) for r in read_jsonl(testset_path)]
    rows += [dict({"src": "handwritten"}, **r) for r in read_jsonl(handwritten_path)]
    if v2_path is None and os.path.abspath(testset_path) == os.path.abspath("evaluation/testdata/dev_legacy.jsonl"):
        v2_path = "evaluation/testdata/independent_benchmark.jsonl"
    if v2_path and os.path.exists(v2_path):
        rows += [dict({"src": "v2_independent"}, **r) for r in read_jsonl(v2_path)]
    if dev2_path and os.path.exists(dev2_path):
        rows += [dict({"src": "dev2"}, **r) for r in read_jsonl(dev2_path)]
    if holdout_path and os.path.exists(holdout_path):
        rows += [dict({"src": "holdout_v3"}, **r) for r in read_jsonl(holdout_path)]
    assigned = assign_benchmark_ids(rows)
    if sets:
        wanted = set(sets)
        assigned = [r for r in assigned if r.get("src") in wanted]
    return assigned


# ------------------------------- 1. test-set generation -------------------------------
def gen(n):
    random.seed(SEED)
    pools = defaultdict(list)
    for c in all_chunks():
        if len(c["text"].split()) >= MIN_WORDS.get(c["type"], 30):
            pools[c["type"]].append(c)
    per = max(1, n // len(pools))
    out = []
    for t, cs in pools.items():
        random.shuffle(cs)
        made = 0
        for c in cs:
            if made >= per:
                break
            o = llm_json(GEN_PROMPT.format(hint=HINT.get(t, ""), ctx=c["text"][:3000]))
            if not o or not o.get("question") or not o.get("answer"):
                continue
            q = str(o["question"]).strip()
            if ngrams(q) & ngrams(c["text"]) or BAD_Q.search(q):   # reject copied 5-word spans / "the passage" phrasing
                continue
            out.append({"q": q, "ref": str(o["answer"]).strip(), "gold_pages": c["pages"], "type": t})
            made += 1
        print(f"{t}: {made}/{per} questions kept")
    with open("testset.jsonl", "w", encoding="utf-8") as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("wrote testset.jsonl - now add handwritten.jsonl (tables, figures, cross-refs, unanswerable)")


# ------------------------------- 2. run the RAG once, cache -------------------------------
def run_answers():
    tests = load_testset()
    existing = read_jsonl("answers.jsonl")
    if existing:
        validate_unique_ids(existing, "answers.jsonl")
    done = {r["id"] for r in existing}
    todo = [r for r in tests if r["id"] not in done]
    print(f"Running RAG answers: total={len(tests)}, already_done={len(done)}, todo={len(todo)}")
    from src.rag.config import load_config
    cfg_raw = load_config().raw
    num_ctx = int(cfg_raw.get("NUM_CTX", 8192))
    # Pre-warm RAG_LLM before loop so CUDA_Host allocation succeeds cleanly
    try:
        ollama.chat(model=RAG_LLM, messages=[{"role": "user", "content": "ok"}],
                    options={"temperature": 0, "seed": SEED, "num_ctx": num_ctx})
    except Exception:
        pass
    try:
        for i, r in enumerate(todo, 1):
            gc.collect()
            t0 = time.time()
            a, ctx, status, err = _answer_with_status(r["q"], max_retries=2)
            lat = time.time() - t0
            retrieved_rows = []
            for attempt in range(1, 4):
                try:
                    retrieved_rows = [{"parent_id": c["parent_id"], "pages": c["pages"]} for c in retrieve(r["q"], max(KS))]
                    break
                except RuntimeError:
                    gc.collect()
                    if attempt == 3:
                        retrieved_rows = []
            row = {
                "id": r["id"],
                "src": r["src"],
                "answerable": r["answerable"],
                "status": status,
                "error": err,
                "answer": a,
                "contexts": ctx,
                "latency": lat,
                "retrieved": retrieved_rows,
            }
            if r["answerable"]:   # same LLM, no retrieval: shows what retrieval adds / rules out "model already knew the book"
                for cb_try in range(1, 4):
                    try:
                        row["closed_book"] = ollama.chat(
                            model=RAG_LLM,
                            options={"temperature": 0, "seed": SEED, "num_ctx": num_ctx},
                            messages=[{"role": "user", "content": f"Answer concisely from your own knowledge: {r['q']}"}],
                        )["message"]["content"]
                        break
                    except Exception as cb_exc:
                        if cb_try == 3:
                            row["closed_book_error"] = str(cb_exc)[:200]
                        else:
                            time.sleep(2 * cb_try)
            append_jsonl("answers.jsonl", row)
            print(f"[{i}/{len(todo)}] {r['id']} ({r['src']}) status={status} {lat:.1f}s")
    finally:
        _unload_ollama(RAG_LLM)


# ------------------------------- 3. local judge (reference-based) -------------------------------
def run_judge():
    _unload_ollama(RAG_LLM)
    tests = {r["id"]: r for r in load_testset()}
    answers = validate_unique_ids(read_jsonl("answers.jsonl"), "answers.jsonl")
    done = {(j["id"], j["which"]) for j in read_jsonl("judgments.jsonl")}
    try:
        for a in answers:
            r = tests.get(a["id"])
            if not r or not r["answerable"]:
                continue
            if a.get("status") == "llm_error":
                continue
            for which in ("rag", "closed_book"):
                cand = a["answer"] if which == "rag" else a.get("closed_book")
                if (a["id"], which) in done or not cand:
                    continue
                j = llm_json(JUDGE_PROMPT.format(q=r["q"], ref=r["ref"], a=cand[:2000]))
                try:
                    s = int(j["score"])
                    assert s in (0, 1, 2)
                except Exception:
                    print("bad judge output for", a["id"], which)
                    continue
                append_jsonl("judgments.jsonl", {"id": a["id"], "which": which, "score": s, "reason": j.get("reason", "")})
        print("judging done")
    finally:
        _unload_ollama(EVAL_MODEL)


# ------------------------------- 4. scoring -------------------------------
def retr_row(retrieved, gold, mode):
    seen, ranked = set(), []
    for c in retrieved:                       # children of the same parent count once
        if c["parent_id"] not in seen:
            seen.add(c["parent_id"])
            ranked.append(set(c["pages"]))
    m = {}
    for k in KS:
        cov = {g for g in gold if any(g in p for p in ranked[:k])}
        m[f"hit@{k}"] = float(bool(cov))
        if mode == "all":                     # cross-reference: fraction of required pages retrieved
            m[f"xref_recall@{k}"] = len(cov) / len(gold)
    rank = next((i + 1 for i, p in enumerate(ranked) if p & set(gold)), None)
    m["mrr@10"] = 1 / rank if rank and rank <= max(KS) else 0.0
    return m

from src.rag.evaluation.answer_metrics import (
    CIT_TAG_RE,
    clean_answer_for_nli as _am_clean_answer_for_nli,
    clean_premise_for_nli,
    split_textbook_sentences,
)


def extract_answer_citations(text):
    """Extract inline citation identifiers before stripping them for NLI."""
    if not text:
        return []
    found = []
    for m in CIT_TAG_RE.finditer(text):
        found.append(m.group(0))
    return found


def clean_answer_for_nli(text):
    """Remove citation tags, HTML sup/sub tags, and markdown syntax without removing factual content."""
    return _am_clean_answer_for_nli(text)


def sentences(text):
    return split_textbook_sentences(text, min_words=4)


def clean_sentences(text, min_words=4):
    return split_textbook_sentences(clean_answer_for_nli(text), min_words=min_words)


def windows(ctxs, size=180, stride=90):
    out = []
    for c in ctxs:
        w = c.split()
        for i in range(0, max(1, len(w) - size + stride), stride):
            out.append(" ".join(w[i:i + size]))
    return out


def context_sentences(ctxs, min_words=4):
    out = []
    for c in ctxs:
        cleaned = clean_premise_for_nli(c or "")
        for s in split_textbook_sentences(cleaned, min_words=min_words):
            out.append(s)
    return out


def _sent_windows(sents, w=2):
    """Return 1-sentence premises plus adjacent w-sentence sliding windows."""
    if w <= 1 or len(sents) < w:
        return list(sents)
    return list(sents) + [" ".join(sents[i:i + w]) for i in range(len(sents) - w + 1)]


_SHORT_NUM_WORDS = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11,
    "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15, "sixteen": 16,
    "seventeen": 17, "eighteen": 18, "nineteen": 19, "twenty": 20,
}
_SHORT_Q_STOP = STOP | {
    "what", "which", "who", "whom", "whose", "when", "where", "why", "how",
    "many", "much", "does", "did", "do", "is", "are", "was", "were", "be",
    "page", "number", "chapter", "section", "table", "row", "rows",
    "column", "columns", "figure", "shown", "shows", "show", "name",
    "called", "starts", "start", "begins", "begin", "predicted", "value",
}


def _clean_short_ocr(text, target_words=()):
    """Strip markdown styling and rejoin OCR-split chapter/topic words using repo fixes."""
    from src.rag.ingestion.cleaner import SPLIT_TITLE_FIXES

    t = re.sub(r"</?(?:sup|sub)[^>]*>", "", text or "")
    t = re.sub(r"[*_`]+", "", t)
    for pat, repl in SPLIT_TITLE_FIXES:
        t = re.sub(pat, repl, t, flags=re.IGNORECASE)
    if target_words:
        tset = {w.lower() for w in target_words}
        t = re.sub(
            r"\b([A-Za-z]{1,6})\s+([a-z]{2,})\b",
            lambda m: (m.group(1) + m.group(2)) if (m.group(1) + m.group(2)).lower() in tset else m.group(0),
            t,
        )
    return t


def _parse_single_number(text):
    t = re.sub(r"(?<=\d)\s*,\s*(?=\d)", "", (text or "").strip().lower())
    t = t.replace("\u2212", "-").replace("\u2013", "-")
    nums = re.findall(r"-?\d+(?:\.\d+)?", t)
    if len(nums) == 1:
        if (
            re.search(r"[+\-*/^=<>±]\s*[^\W\d_]", t)
            or re.search(r"(?:^|\b)[a-z]\s*[+\-*/^=<>±]\s*-?\d|[^\W\d_][+\-*/^=<>±]\s*-?\d", t)
            or re.search(r"[\u0370-\u03ff\u1f00-\u1fff]", t)
            or re.search(r"\d[^\W\d_]", t)
        ):
            return None
        try:
            val = float(nums[0])
            return int(val) if val.is_integer() else val
        except ValueError:
            pass
    for tok in re.findall(r"[a-z]+", t):
        if tok in _SHORT_NUM_WORDS:
            return _SHORT_NUM_WORDS[tok]
    return None


def _short_tokens(text, drop_q_stop=True):
    toks = re.findall(r"[a-z0-9]+", (text or "").lower())
    drops = _SHORT_Q_STOP if drop_q_stop else STOP
    return [t for t in toks if t not in drops]


def _effective_table_headers(tb):
    """Merge multi-row column headers (e.g. 'Predicted' + 'Total Time') cleanly."""
    hdr = [_clean_short_ocr(c).strip() for c in tb["header_row"]]
    rows = tb["data_rows"]
    start_row = 0
    if rows and not any(re.search(r"\d", c) for c in rows[0]):
        sub = [_clean_short_ocr(c).strip() for c in rows[0]]
        if any(not h for h in hdr) or len({h for h in hdr if h}) < len(hdr):
            hdr = [f"{h} {s}".strip() for h, s in zip(hdr, sub)]
            start_row = 1
    return hdr, rows[start_row:]


def _score_table_row_match(row_cells, headers, q_tokens, ans_clean, ans_num, question=""):
    """Score how well a table/TOC row matches the query entity and whether the target cell matches ans."""
    q_words = {t for t in q_tokens if not t.isdigit()}
    if not q_words:
        return None
    clean_cells = [_clean_short_ocr(c, target_words=q_words).strip() for c in row_cells]
    joined = _clean_short_ocr(" ".join(clean_cells), target_words=q_words)
    title_only = re.sub(r"\.\s*\.", " ", joined)
    title_words = {t for t in _short_tokens(title_only, drop_q_stop=True) if not t.isdigit()}
    overlap = len(q_words & title_words)
    if overlap == 0:
        return None
    extra = len(title_words - q_words)
    ans_norm = re.sub(r"\s+", " ", ans_clean).strip().lower()

    order_bonus = 0
    if question:
        ord_m = re.search(r"\bfrom\s+([a-z0-9_]+)\s+to\s+([a-z0-9_]+)\b", question, re.I)
        if ord_m:
            src_tok, dst_tok = ord_m.group(1).lower(), ord_m.group(2).lower()
            joined_low = joined.lower()
            src_m = re.search(rf"\b{re.escape(src_tok)}\b", joined_low)
            dst_m = re.search(rf"\b{re.escape(dst_tok)}\b", joined_low)
            if src_m and dst_m:
                order_bonus = 1 if src_m.start() < dst_m.start() else -1

    ans_math_norm = re.sub(r"\s+", "", _normalize_math_tokens(ans_clean)) if ans_num is None else ""

    if headers:
        col_scores = [len((set(_short_tokens(h, drop_q_stop=False)) - STOP) & set(q_tokens)) for h in headers]
        max_col = max(col_scores) if col_scores else 0
        if max_col > 0:
            best_cols = [j for j, sc in enumerate(col_scores) if sc == max_col and j < len(clean_cells)]
            col_hit = any(
                ans_norm == clean_cells[j].lower()
                or (ans_num is not None and _parse_single_number(clean_cells[j]) == ans_num)
                or (
                    ans_num is None
                    and ans_math_norm
                    and ans_math_norm == re.sub(r"\s+", "", _normalize_math_tokens(clean_cells[j]))
                )
                for j in best_cols
            )
            return (overlap, (order_bonus, -extra), bool(col_hit), f"col={[headers[j] for j in best_cols]}")

    row_nums = re.findall(r"-?\d+(?:\.\d+)?", joined)
    if ans_num is not None and row_nums:
        val_hit = float(row_nums[-1]) == float(ans_num)
    else:
        val_hit = ans_norm in joined.lower() or (
            bool(ans_math_norm)
            and ans_math_norm in re.sub(r"\s+", "", _normalize_math_tokens(joined))
        )
    return (overlap, (order_bonus, -extra), bool(val_hit), f"row={joined[:80]}")


def _contextualize_short_claim(question, ans_text):
    """Turn a (question, short_answer) pair into an explicit declarative hypothesis without extra claims."""
    qc = re.sub(r"\s+", " ", (question or "")).strip().rstrip("?.!")
    ac = clean_answer_for_nli(ans_text).strip().rstrip(".")
    m = re.match(r"^(?:what|which)\s+(?:is|are|was|were)\s+(.+)$", qc, re.I)
    if m:
        subj = re.sub(r"\s+in\s+the\s+table$", "", m.group(1), flags=re.I).strip()
        if subj.lower().startswith(("the ", "a ", "an ")):
            return f"{subj[0].upper() + subj[1:]} is {ac}."
        return f"The {subj} is {ac}."
    return f"For '{qc}', the answer is {ac}."


def _normalize_math_tokens(s):
    import unicodedata

    t = unicodedata.normalize("NFKD", s or "").lower()
    t = t.replace("\u0307", " dot ").replace("\u0304", " bar ")
    t = "".join(ch for ch in t if not unicodedata.combining(ch))
    t = re.sub(r"(?<=\d)\s*,\s*(?=\d)", "", t)
    for sym, ascii_rep in [
        ("θ", " theta "), ("γ", " gamma "), ("λ", " lambda "),
        ("π", " pi "), ("α", " alpha "), ("∗", "*"), ("−", "-"),
        ("–", "-"), ("∈", " in "), ("_", " "),
    ]:
        t = t.replace(sym, ascii_rep)
    t = re.sub(r"</?(?:sup|sub)[^>]*>", "", t)
    return re.sub(r"[*_`]", " ", t)


def _short_core_evidence_present(ans_text, ctxs):
    """Require every meaningful token/symbol in a short answer to appear in retrieved contexts."""
    ac = _normalize_math_tokens(clean_answer_for_nli(ans_text))
    ctxs_norm = _normalize_math_tokens(" ".join(_clean_short_ocr(c) for c in ctxs))
    toks = [t for t in re.findall(r"[a-z0-9]+", ac) if t not in STOP]
    if not toks:
        return False
    ctxs_compact = re.sub(r"\s+", "", ctxs_norm)
    for tok in toks:
        if re.search(rf"\b{re.escape(tok)}\b", ctxs_norm):
            continue
        if len(tok) >= 3 and tok in ctxs_compact:
            continue
        return False
    return True


def evaluate_short_answer_faithfulness(question, answer_text, ctxs, nli=None, ent_idx=1, nli_cache=None):
    """Verify short factual answers (<4 words) without lowering NLI thresholds.

    Routes by evidence type:
    1. Abstentions -> status='abstained', score=None (tracked in refusal metrics).
    2. Table dimension queries ('number of columns/rows') -> strict Markdown table shape check.
    3. Structured Markdown table / TOC row numeric lookups -> column- & row-aligned cell matching.
    4. Prose / formula / single-term / short-definition answers -> core lexical/math evidence gate
       followed by question-contextualized NLI at strict argmax == entailment.
    """
    from src.rag.chunking.strategies import find_tables

    if not isinstance(answer_text, str) or not answer_text.strip():
        return {"status": "invalid_answer", "score": None, "method": "invalid", "detail": ""}
    if REFUSE_RE.search(answer_text):
        return {"status": "abstained", "score": None, "method": "abstention", "detail": "refusal matched"}
    if not ctxs:
        return {"status": "missing_context", "score": None, "method": "missing_context", "detail": ""}

    ans_clean = clean_answer_for_nli(answer_text)
    parsed_num = _parse_single_number(ans_clean)
    all_valid_tables, all_malformed = [], []
    for c in ctxs:
        vt, mt = find_tables(_clean_short_ocr(c))
        all_valid_tables.extend(vt)
        all_malformed.extend(mt)

    dim_m = re.search(r"\b(?:number\s+of|how\s+many)\s+(columns|cols|rows)\b", question or "", re.I)
    if dim_m:
        kind = "cols" if dim_m.group(1).lower().startswith("col") else "rows"
        if not all_valid_tables or parsed_num is None:
            detail = "no valid Markdown table in contexts" if not all_valid_tables else "non-numeric answer"
            return {"status": "evaluated", "score": 0.0, "method": "table_dimension", "detail": detail}
        ok = any((tb["n_cols"] if kind == "cols" else tb["n_rows"]) == parsed_num for tb in all_valid_tables)
        return {"status": "evaluated", "score": 1.0 if ok else 0.0, "method": "table_dimension", "detail": f"tables={len(all_valid_tables)}"}

    q_toks = _short_tokens(question, drop_q_stop=True)
    if (all_valid_tables or all_malformed) and (parsed_num is not None or re.search(r"\d", ans_clean)):
        candidates = []
        for tb in all_valid_tables:
            hdrs, data_rows = _effective_table_headers(tb)
            for row in data_rows:
                hit_tuple = _score_table_row_match(row, hdrs, q_toks, ans_clean, parsed_num, question=question)
                if hit_tuple is not None:
                    candidates.append(hit_tuple)
        for mt in all_malformed:
            for line in mt["table_text"].splitlines():
                if "|" not in line:
                    continue
                cells = [c.strip() for c in line.split("|") if c.strip()]
                hit_tuple = _score_table_row_match(cells, [], q_toks, ans_clean, parsed_num, question=question)
                if hit_tuple is not None:
                    candidates.append(hit_tuple)
        if candidates:
            candidates.sort(key=lambda x: (x[0], x[1], x[2]), reverse=True)
            top_tier = (candidates[0][0], candidates[0][1])
            hit = any(c[2] for c in candidates if (c[0], c[1]) == top_tier)
            if parsed_num is not None or hit:
                return {
                    "status": "evaluated",
                    "score": 1.0 if hit else 0.0,
                    "method": "structured_table",
                    "detail": f"ov={top_tier[0]} {candidates[0][3]}",
                }

    if not _short_core_evidence_present(answer_text, ctxs):
        return {
            "status": "evaluated",
            "score": 0.0,
            "method": "short_lexical_reject",
            "detail": f"missing core token for {ans_clean!r}",
        }

    if nli is None:
        return {"status": "evaluator_error", "score": None, "method": "contextualized_nli", "detail": "nli model unavailable"}

    hyp = _contextualize_short_claim(question, answer_text)
    norm_ctxs = [_clean_short_ocr(c) for c in ctxs]
    premises = context_sentences(norm_ctxs, min_words=4) + windows(norm_ctxs, size=60, stride=30)
    if not premises:
        premises = norm_ctxs
    cache = nli_cache if nli_cache is not None else {}
    pairs = [(p, hyp) for p in premises]
    missing = [p for p in pairs if p not in cache]
    if missing:
        preds = np.asarray(nli.predict(missing, batch_size=4, show_progress_bar=False)).argmax(axis=1)
        for p, pred in zip(missing, preds):
            cache[p] = int(pred)
    def _is_entailed(val):
        if isinstance(val, (int, np.integer)):
            return int(val) == ent_idx
        arr = np.asarray(val)
        return (int(arr) if arr.ndim == 0 else int(arr.argmax())) == ent_idx
    ent_ok = any(_is_entailed(cache[p]) for p in pairs)
    return {
        "status": "evaluated",
        "score": 1.0 if ent_ok else 0.0,
        "method": "contextualized_nli",
        "detail": hyp,
    }


def score(work_dir=".", strict_ids=True, skip_nli=False):
    if not skip_nli:
        from sentence_transformers import CrossEncoder
        from eval_ragas_50 import (
            _clean_premise_text,
            _detect_nli_indices,
            _split_clean_claims,
            analyze_nli_and_hallucination,
        )

        nli_device = "cpu"
        nli_batch_size = 16
        torch_threads = 1
        try:
            import torch

            if torch.cuda.is_available():
                nli_device = "cuda"
                nli_batch_size = 32
            else:
                torch_threads = min(8, os.cpu_count() or 4)
                torch.set_num_threads(torch_threads)
        except Exception:
            pass

        try:
            nli = CrossEncoder(NLI_MODEL, device=nli_device, max_length=512)
        except RuntimeError:
            nli_device = "cpu"
            nli_batch_size = 16
            try:
                import torch

                torch_threads = min(8, os.cpu_count() or 4)
                torch.set_num_threads(torch_threads)
            except Exception:
                pass
            nli = CrossEncoder(NLI_MODEL, device="cpu", max_length=512)

        ENT, CONTRA, NEU = _detect_nli_indices(nli)
    else:
        nli = None
        nli_device = "skipped"
        nli_batch_size = 0
        torch_threads = 0
        ENT, CONTRA, NEU = None, None, None
    nli_argmax_cache = {}
    nli_prob_cache = {}
    all_claim_rows = []
    t_score_start = time.time()

    def _wd_or_root(fname, fallback):
        in_wd = os.path.join(work_dir, fname)
        if os.path.exists(in_wd):
            return in_wd
        return fallback if os.path.abspath(work_dir) == os.path.abspath(".") else ""

    t_path = _wd_or_root("testset.jsonl", "evaluation/testdata/dev_legacy.jsonl")
    h_path = _wd_or_root("handwritten.jsonl", "evaluation/testdata/unanswerable_stress.jsonl")
    v2_path = _wd_or_root("testset_v2.jsonl", "evaluation/testdata/independent_benchmark.jsonl")
    tests = load_testset(
        testset_path=t_path,
        handwritten_path=h_path,
        v2_path=v2_path,
    )
    raw_answers = read_jsonl(os.path.join(work_dir, "answers.jsonl"))
    if strict_ids and raw_answers:
        validate_unique_ids(raw_answers, "answers.jsonl")
    ans_by_id = {a["id"]: a for a in raw_answers}
    judg = {(j["id"], j["which"]): j["score"] / 2 for j in read_jsonl(os.path.join(work_dir, "judgments.jsonl"))}

    per = []
    status_counts = Counter()
    faith_status_counts = Counter()
    short_status_counts = Counter()
    pipeline_error_ids = []

    manual_refusal_path = os.path.join(work_dir, "unanswerable_manual_audit.json")
    manual_refusals = {}
    if os.path.exists(manual_refusal_path):
        manual_refusals = json.loads(open(manual_refusal_path, encoding="utf-8").read())

    if not skip_nli:
        print(
            f"NLI scoring device={nli_device} batch_size={nli_batch_size} threads={torch_threads} benchmark={len(tests)} rows",
            flush=True,
        )
    else:
        print(f"Scoring benchmark={len(tests)} rows (--skip-nli: skipping CPU NLI faithfulness)", flush=True)
    for q_idx, r in enumerate(tests, 1):
        q_t0 = time.time()
        a = ans_by_id.get(r["id"])
        m = {
            "id": r["id"],
            "type": r["type"],
            "src": r["src"],
            "answerable": r["answerable"],
        }
        if a is None:
            m["eval_status"] = "missing_output"
            m["faithfulness_status"] = "missing_output"
            status_counts[m["eval_status"]] += 1
            faith_status_counts[m["faithfulness_status"]] += 1
            per.append(m)
            continue

        ans_text = a.get("answer")
        ctxs = a.get("contexts") or []
        citations = extract_answer_citations(ans_text or "")
        m["extracted_citations"] = citations
        m["citation_count"] = len(citations)
        m["latency"] = a.get("latency", 0.0)

        if a.get("status") == "llm_error":
            m["eval_status"] = "pipeline_error"
            m["faithfulness_status"] = "pipeline_error"
            m["pipeline_error"] = a.get("error") or "llm_error"
            pipeline_error_ids.append(r["id"])
            status_counts[m["eval_status"]] += 1
            faith_status_counts[m["faithfulness_status"]] += 1
            per.append(m)
            continue

        if not isinstance(ans_text, str) or not ans_text.strip():
            m["eval_status"] = "invalid_answer"
            m["faithfulness_status"] = "invalid_answer"
            status_counts[m["eval_status"]] += 1
            faith_status_counts[m["faithfulness_status"]] += 1
            per.append(m)
            continue

        refused = float(bool(REFUSE_RE.search(ans_text)))
        if not r["answerable"]:
            if r["id"] in manual_refusals:
                refused = float(bool(manual_refusals[r["id"]].get("refused")))
            m["unanswerable_refusal_rate"] = refused
            m["eval_status"] = "abstained" if refused else "evaluated"
            m["faithfulness_status"] = "abstained" if refused else "not_applicable"
            status_counts[m["eval_status"]] += 1
            faith_status_counts[m["faithfulness_status"]] += 1
            per.append(m)
            continue

        if r["gold_pages"]:
            m.update(retr_row(a.get("retrieved", []), r["gold_pages"], "all" if r["type"] == "crossref" else "any"))
        m["ctx_recall_lexical"] = lex_recall(r["ref"], ctxs)
        m["answer_token_recall"] = lex_recall(r["ref"], [ans_text])
        if (r["id"], "rag") in judg:
            m["correctness_judge"] = judg[(r["id"], "rag")]
        if (r["id"], "closed_book") in judg:
            m["closed_book_correctness"] = judg[(r["id"], "closed_book")]
        if "correctness_judge" in m and "closed_book_correctness" in m:
            m["rag_gain_over_closed_book"] = m["correctness_judge"] - m["closed_book_correctness"]
        m["false_refusal_rate"] = refused

        raw_sents = [s for s in sentences(ans_text) if not REFUSE_RE.search(s)]
        cln_sents = [s for s in clean_sentences(ans_text, min_words=4) if not REFUSE_RE.search(s)]
        if refused and not cln_sents:
            m["eval_status"] = "abstained"
            m["faithfulness_status"] = "abstained"
        elif skip_nli:
            m["eval_status"] = "evaluated"
            m["faithfulness_status"] = "skipped_nli"
        else:
            m["eval_status"] = "evaluated"
            if not cln_sents:
                m["faithfulness_status"] = "excluded_too_short"
                try:
                    sa_res = evaluate_short_answer_faithfulness(
                        r["q"], ans_text, ctxs, nli=nli, ent_idx=ENT, nli_cache=nli_argmax_cache
                    )
                    m["short_answer_faithfulness_status"] = sa_res["status"]
                    m["short_answer_faithfulness_method"] = sa_res["method"]
                    m["short_answer_faithfulness_detail"] = sa_res.get("detail", "")
                    short_status_counts[sa_res["status"]] += 1
                    if sa_res["score"] is not None:
                        m["faithfulness_short_answer"] = sa_res["score"]
                        m["faithfulness_nli_sent_plus_short"] = sa_res["score"]
                except Exception as e:
                    m["short_answer_faithfulness_status"] = "evaluator_error"
                    m["short_answer_faithfulness_method"] = "error"
                    m["short_answer_faithfulness_detail"] = f"{type(e).__name__}: {e}"
                    short_status_counts["evaluator_error"] += 1
            elif not ctxs:
                m["faithfulness_status"] = "missing_context"
            else:
                try:
                    nli_metrics, claim_rows = analyze_nli_and_hallucination(
                        r["q"],
                        ans_text,
                        ctxs,
                        nli=nli,
                        ent_idx=ENT,
                        contra_idx=CONTRA,
                        nli_cache=nli_prob_cache,
                        qid=r["id"],
                        batch_size=nli_batch_size,
                        show_progress_bar=True,
                    )
                    m["faithfulness_nli"] = nli_metrics["faithfulness_nli"]
                    m["nli_entailed"] = nli_metrics["nli_entailed"]
                    m["nli_neutral"] = nli_metrics["nli_neutral"]
                    m["nli_contradicted"] = nli_metrics["nli_contradicted"]
                    m["has_contradiction"] = nli_metrics["has_contradiction"]
                    m["n_claims"] = nli_metrics["n_claims"]
                    m["nli_entailed_count"] = nli_metrics["nli_entailed_count"]
                    m["nli_neutral_count"] = nli_metrics["nli_neutral_count"]
                    m["nli_contradicted_count"] = nli_metrics["nli_contradicted_count"]
                    if nli_metrics.get("short_method") is None and claim_rows:
                        all_claim_rows.extend(claim_rows)

                    clean_ctxs = [_clean_premise_text(c) for c in ctxs if (c or "").strip()]
                    claims_clean = _split_clean_claims(ans_text, min_words=4)
                    w60_clean = [p for p in windows(clean_ctxs, size=60, stride=30) if p.strip()]
                    csents_clean = [p for p in context_sentences(clean_ctxs, min_words=4) if p.strip()]
                    csents_2w = [p for p in _sent_windows(csents_clean, w=2) if p.strip()]
                    if claims_clean and w60_clean and all((pr, cl) in nli_prob_cache for cl in claims_clean for pr in w60_clean):
                        m["faithfulness_nli_60w"] = round(
                            sum(1 for cl in claims_clean if max(float(nli_prob_cache[(pr, cl)][ENT]) for pr in w60_clean) >= 0.50) / len(claims_clean),
                            4,
                        )
                    if claims_clean and csents_2w:
                        missing_sent_pairs = [
                            (pr, cl)
                            for cl in claims_clean
                            for pr in csents_2w
                            if (pr, cl) not in nli_prob_cache
                        ]
                        if missing_sent_pairs:
                            logits = np.asarray(
                                nli.predict(missing_sent_pairs, batch_size=nli_batch_size, show_progress_bar=False)
                            )
                            if logits.ndim == 1:
                                logits = logits.reshape(1, -1)
                            ex = np.exp(logits - logits.max(axis=1, keepdims=True))
                            probs = ex / ex.sum(axis=1, keepdims=True)
                            for pair, row_probs in zip(missing_sent_pairs, probs):
                                nli_prob_cache[pair] = row_probs
                        f_sent = round(
                            sum(
                                1
                                for cl in claims_clean
                                if max(float(nli_prob_cache[(pr, cl)][ENT]) for pr in csents_2w) >= 0.50
                            )
                            / len(claims_clean),
                            4,
                        )
                        m["faithfulness_nli_sent"] = f_sent
                        m["faithfulness_nli_sent_plus_short"] = f_sent
                    elif not claims_clean and nli_metrics.get("short_method") is not None:
                        m["faithfulness_nli_sent_plus_short"] = nli_metrics["faithfulness_nli"]
                    m["faithfulness_status"] = "evaluated"
                except Exception as e:
                    m["faithfulness_status"] = "evaluator_error"
                    m["faithfulness_error"] = f"{type(e).__name__}: {e}"

        if r["answerable"] and not skip_nli:
            print(
                f"  [score {q_idx}/{len(tests)}] {r['id']} ({r['src']}) "
                f"faith={m.get('faithfulness_status')} claims={m.get('n_claims', 0)} "
                f"{time.time() - q_t0:.1f}s (elapsed {time.time() - t_score_start:.1f}s)",
                flush=True,
            )

        status_counts[m["eval_status"]] += 1
        faith_status_counts[m["faithfulness_status"]] += 1
        per.append(m)

    skip_keys = {
        "id", "type", "src", "latency", "answerable", "eval_status",
        "faithfulness_status", "extracted_citations", "citation_count", "faithfulness_error",
        "pipeline_error", "short_answer_faithfulness_status", "short_answer_faithfulness_method",
        "short_answer_faithfulness_detail",
        "n_claims", "nli_entailed_count", "nli_neutral_count", "nli_contradicted_count",
    }

    def _metric_ci(vals, key):
        if not vals:
            return None
        arr = np.asarray(vals, float)
        prop_prefixes = ("hit@", "false_refusal_rate", "unanswerable_refusal_rate", "has_contradiction", "faithfulness_short_answer")
        is_binary = bool(np.all((arr == 0.0) | (arr == 1.0)))
        if is_binary and any(key == p or key.startswith(p) for p in prop_prefixes):
            n = len(arr)
            k = int(round(float(arr.sum())))
            return {"mean": round(float(arr.mean()), 3), "ci95": wilson_ci(k, n), "ci_method": "wilson", "n": n}
        out = ci(arr)
        if out is not None:
            out["ci_method"] = "bootstrap"
        return out

    def table(rows):
        keys = sorted({k for m in rows for k in m if k not in skip_keys})
        return {k: _metric_ci([m[k] for m in rows if k in m], k) for k in keys}

    def _micro_nli_summary(rows):
        n_claims = sum(int(m.get("n_claims", 0)) for m in rows)
        ent = sum(int(m.get("nli_entailed_count", 0)) for m in rows)
        neu = sum(int(m.get("nli_neutral_count", 0)) for m in rows)
        con = sum(int(m.get("nli_contradicted_count", 0)) for m in rows)
        if n_claims == 0:
            return {"n_claims": 0}
        return {
            "n_claims": n_claims,
            "entailed": ent,
            "neutral": neu,
            "contradicted": con,
            "entailed_rate": {"mean": round(ent / n_claims, 4), "ci95": wilson_ci(ent, n_claims), "ci_method": "wilson", "n": n_claims},
            "neutral_rate": {"mean": round(neu / n_claims, 4), "ci95": wilson_ci(neu, n_claims), "ci_method": "wilson", "n": n_claims},
            "contradicted_rate": {"mean": round(con / n_claims, 4), "ci95": wilson_ci(con, n_claims), "ci_method": "wilson", "n": n_claims},
        }

    def _lat_stats(rows):
        lats = [m["latency"] for m in rows if "latency" in m]
        return {
            "p50": round(float(np.percentile(lats, 50)), 2) if lats else 0.0,
            "p95": round(float(np.percentile(lats, 95)), 2) if lats else 0.0,
            "n": len(lats),
        }

    sources_present = sorted({m["src"] for m in per})
    multi_source = len(sources_present) > 1

    res = {
        "reporting_mode": "per_source_only" if multi_source else "single_source",
        "pooled_combined_omitted": multi_source,
        "pipeline_error_count": len(pipeline_error_ids),
        "pipeline_error_ids": pipeline_error_ids,
        "nli_skipped": bool(skip_nli),
        "nli_config": {
            "model": NLI_MODEL,
            "skipped": bool(skip_nli),
            "ent_idx": ENT,
            "contra_idx": CONTRA,
            "neu_idx": NEU,
            "entail_threshold": 0.50,
            "contra_threshold": 0.90,
            "implementation": "eval_ragas_50.analyze_nli_and_hallucination",
        },
        "sources": {},
    }

    if not multi_source:
        lat = [m["latency"] for m in per if "latency" in m]
        res["n_questions"] = len(per)
        res["status_counts"] = dict(status_counts)
        res["faithfulness_status_counts"] = dict(faith_status_counts)
        res["short_answer_status_counts"] = dict(short_status_counts)
        res["overall"] = table(per)
        res["overall_nli_micro"] = _micro_nli_summary(per)
        res["denominators"] = {
            k: {"evaluated_n": v["n"], "total_n": len(per)}
            for k, v in res["overall"].items() if v is not None
        }
        res["latency_s"] = {
            "p50": round(float(np.percentile(lat, 50)), 2) if lat else 0.0,
            "p95": round(float(np.percentile(lat, 95)), 2) if lat else 0.0,
        }
        for t in sorted({m["type"] for m in per}):
            res[f"type:{t}"] = table([m for m in per if m["type"] == t])

    for s in sources_present:
        s_rows = [m for m in per if m["src"] == s]
        res[f"src:{s}"] = table(s_rows)
        res["sources"][s] = {
            "n": len(s_rows),
            "answerable_n": sum(1 for m in s_rows if m["answerable"]),
            "unanswerable_n": sum(1 for m in s_rows if not m["answerable"]),
            "status_counts": dict(Counter(m["eval_status"] for m in s_rows)),
            "faithfulness_status_counts": dict(Counter(m["faithfulness_status"] for m in s_rows)),
            "pipeline_error_ids": [m["id"] for m in s_rows if m["eval_status"] == "pipeline_error"],
            "latency_s": _lat_stats(s_rows),
            "nli_micro": _micro_nli_summary([m for m in s_rows if m["answerable"]]),
        }
        for t in sorted({m["type"] for m in s_rows}):
            res[f"src:{s}:type:{t}"] = table([m for m in s_rows if m["type"] == t])
        if s in ("v2_independent", "dev2", "holdout_v3"):
            s_ans = [m for m in s_rows if m["answerable"]]
            s_unans = [m for m in s_rows if not m["answerable"]]
            res[f"src:{s}:answerable"] = table(s_ans)
            res[f"src:{s}:unanswerable"] = table(s_unans)
        if s == "dev":
            deictic_5 = {"097a45aa", "0614f8c9", "bd35cbb3", "e1818985_759e", "e1818985_1bb1"}
            if any(m["id"] in deictic_5 for m in s_rows):
                clean_dev = [m for m in s_rows if m["id"] not in deictic_5]
                res["src:dev_non_deictic"] = table(clean_dev)
                res["sources"]["dev_non_deictic"] = {
                    "n": len(clean_dev),
                    "answerable_n": sum(1 for m in clean_dev if m["answerable"]),
                    "unanswerable_n": sum(1 for m in clean_dev if not m["answerable"]),
                    "status_counts": dict(Counter(m["eval_status"] for m in clean_dev)),
                    "faithfulness_status_counts": dict(Counter(m["faithfulness_status"] for m in clean_dev)),
                    "pipeline_error_ids": [m["id"] for m in clean_dev if m["eval_status"] == "pipeline_error"],
                    "latency_s": _lat_stats(clean_dev),
                    "nli_micro": _micro_nli_summary([m for m in clean_dev if m["answerable"]]),
                }

    json.dump(res, open(os.path.join(work_dir, "results.json"), "w", encoding="utf-8"), indent=2)
    with open(os.path.join(work_dir, "per_question.jsonl"), "w", encoding="utf-8") as f:
        for m in per:
            f.write(json.dumps(m, ensure_ascii=False) + "\n")
    with open(os.path.join(work_dir, "nli_claims.jsonl"), "w", encoding="utf-8") as f:
        for cr in all_claim_rows:
            f.write(json.dumps(cr, ensure_ascii=False) + "\n")

    print(f"pipeline_error_count={len(pipeline_error_ids)} ids={pipeline_error_ids}  nli_claims={len(all_claim_rows)}")
    if not multi_source:
        print(f"n={res['n_questions']}  statuses={res['status_counts']}  faith_statuses={res['faithfulness_status_counts']}")
        print(f"latency p50/p95 = {res['latency_s']['p50']}/{res['latency_s']['p95']} s")
        for k, v in res["overall"].items():
            print(f"{k:28s} {v['mean']:.3f}  95% CI ({v['ci_method']}) [{v['ci95'][0]:.3f}, {v['ci95'][1]:.3f}]  n={v['n']}/{len(per)}")
    else:
        print("Reporting PER SOURCE ONLY (no pooled combined figure):")
        for s in sources_present:
            meta = res["sources"][s]
            print(f"\n=== SOURCE: {s} (n={meta['n']}, ans={meta['answerable_n']}, unans={meta['unanswerable_n']}, "
                  f"latency p50/p95={meta['latency_s']['p50']}/{meta['latency_s']['p95']}s, errors={meta['pipeline_error_ids']}) ===")
            rows_to_print = res["src:v2_independent:answerable"] if s == "v2_independent" else res[f"src:{s}"]
            denom_n = meta["answerable_n"] if s == "v2_independent" else meta["n"]
            if s == "v2_independent":
                print("  --- v2_independent answerables (n=44) ---")
            for k, v in rows_to_print.items():
                if v:
                    print(f"  {k:28s} {v['mean']:.3f}  95% CI ({v['ci_method']}) [{v['ci95'][0]:.3f}, {v['ci95'][1]:.3f}]  n={v['n']}/{denom_n}")
            nm = meta["nli_micro"]
            if nm.get("n_claims", 0) > 0:
                print(f"  [nli_micro n_claims={nm['n_claims']}] "
                      f"ent={nm['entailed_rate']['mean']:.3f} [{nm['entailed_rate']['ci95'][0]:.3f}, {nm['entailed_rate']['ci95'][1]:.3f}], "
                      f"neu={nm['neutral_rate']['mean']:.3f} [{nm['neutral_rate']['ci95'][0]:.3f}, {nm['neutral_rate']['ci95'][1]:.3f}], "
                      f"con={nm['contradicted_rate']['mean']:.3f} [{nm['contradicted_rate']['ci95'][0]:.3f}, {nm['contradicted_rate']['ci95'][1]:.3f}]")
            if s == "v2_independent":
                print("  --- v2_independent unanswerables (n=6, separate from handwritten 20) ---")
                for k, v in res["src:v2_independent:unanswerable"].items():
                    if v:
                        print(f"    {k:26s} {v['mean']:.3f}  95% CI ({v['ci_method']}) [{v['ci95'][0]:.3f}, {v['ci95'][1]:.3f}]  n={v['n']}")
    print("full breakdown by source -> results.json")


# ------------------------------- 5. import independent V2 test set -------------------------------
def import_v2(src_path="evaluation/testdata/independent_benchmark.jsonl", dest_path="evaluation/testdata/independent_benchmark.jsonl"):
    """
    Import an independently-collected 50-Q set as source="v2_independent".
    The file must be JSONL with fields: q, ref, gold_pages, type.
    Records are written to dest_path with src="v2_independent" added.
    Does NOT modify testset.jsonl or handwritten.jsonl.
    """
    if not os.path.exists(src_path):
        print(f"[import-v2] Source file not found: {src_path}")
        print("  Create data/final_testset.jsonl with JSONL records: {q, ref, gold_pages, type}")
        return

    raw = read_jsonl(src_path)
    if not raw:
        print(f"[import-v2] {src_path} is empty – nothing to import.")
        return

    rows = [dict(r, src="v2_independent") for r in raw]
    rows = assign_benchmark_ids(rows)

    with open(dest_path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"[import-v2] Imported {len(rows)} records from {src_path} → {dest_path}")
    print("  src label: 'v2_independent'  (independent 50-Q benchmark; 'holdout' reserved for original 18-Q disjoint-page set)")
    print("  Included automatically by load_testset() alongside dev (testset.jsonl) and handwritten.jsonl.")


# ------------------------------- 6. validate the judge against a human -------------------------------
def humancheck(n=20):
    random.seed(SEED)
    tests = {r["id"]: r for r in load_testset()}
    ans = {a["id"]: a for a in read_jsonl("answers.jsonl")}
    j = [x for x in read_jsonl("judgments.jsonl") if x["which"] == "rag"]
    pick = random.sample(j, min(n, len(j)))
    with open("human_check.csv", "w", newline="", encoding="utf-8") as f:   # judge score hidden -> blind labelling
        w = csv.writer(f)
        w.writerow(["id", "question", "reference", "answer", "human"])
        for x in pick:
            w.writerow([x["id"], tests[x["id"]]["q"], tests[x["id"]]["ref"], ans[x["id"]]["answer"], ""])
    json.dump({x["id"]: x["score"] for x in pick}, open("human_check_key.json", "w"))
    print(f"fill the 'human' column in human_check.csv with 0/1/2 ({len(pick)} rows), then run: agree")

def agree():
    key = json.load(open("human_check_key.json"))
    rows = [r for r in csv.DictReader(open("human_check.csv", encoding="utf-8")) if r["human"].strip() != ""]
    h = [int(r["human"]) for r in rows]
    jd = [key[r["id"]] for r in rows]
    n = len(h)
    k = sum(a == b for a, b in zip(h, jd))
    po = k / n if n else 0.0
    pe = sum((h.count(l) / n) * (jd.count(l) / n) for l in (0, 1, 2)) if n else 0.0
    kappa = (po - pe) / (1 - pe) if pe < 1 else 1.0
    lo, hi = wilson_ci(k, n)
    print(f"n={n}  exact={k}/{n} ({po:.3f}, 95% Wilson CI [{lo:.3f}, {hi:.3f}])  Cohen's kappa={kappa:.3f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["gen", "answer", "judge", "score", "humancheck", "agree", "import-v2"])
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--src", default="evaluation/testdata/independent_benchmark.jsonl", help="Source JSONL for import-v2")
    ap.add_argument("--dest", default="evaluation/testdata/independent_benchmark.jsonl", help="Destination JSONL for import-v2")
    ap.add_argument("--skip-nli", action="store_true", help="Skip NLI faithfulness scoring during score")
    a = ap.parse_args()
    {"gen": lambda: gen(a.n), "answer": run_answers, "judge": run_judge, "score": lambda: score(skip_nli=a.skip_nli),
     "humancheck": humancheck, "agree": agree,
     "import-v2": lambda: import_v2(src_path=a.src, dest_path=a.dest)}[a.cmd]()