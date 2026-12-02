"""
strategies.py — Chunking strategies for prose text, tables, figures, and formulas.
"""

import math
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

TABLE_ROW_RE = re.compile(r"^[ \t]*\|.+\|[ \t]*$", re.MULTILINE)
TABLE_SEP_RE = re.compile(r"^[ \t]*\|[-: |]+\|[ \t]*$")


def word_count(text: str) -> int:
    return len(text.split())


def normalize_label(raw: str) -> str:
    """'Fig. 2.1' → 'figure 2.1', 'TABLE 3' → 'table 3'"""
    s = raw.lower().strip()
    s = re.sub(r"\bfig\.?(?!\w)", "figure", s)
    s = re.sub(r"\s+", " ", s)
    return s.strip()


def sentence_split(text: str) -> List[str]:
    """Split on sentence boundaries (. ? !) followed by whitespace."""
    return re.split(r"(?<=[.?!])\s+", text.strip())


def text_chunks(text: str, chunk_words: int, overlap_pct: float) -> List[str]:
    """
    Sentence-aware sliding-window chunker with proportional overlap (~200 words).
    Never cuts mid-sentence.
    """
    sentences = sentence_split(text)
    overlap_target = math.ceil(chunk_words * overlap_pct)
    chunks, current, current_wc = [], [], 0

    for sent in sentences:
        swc = word_count(sent)
        if current_wc + swc > chunk_words and current:
            chunks.append(" ".join(current))
            overlap, owc = [], 0
            for s in reversed(current):
                swc2 = word_count(s)
                if owc + swc2 <= overlap_target:
                    overlap.insert(0, s)
                    owc += swc2
                else:
                    break
            current = overlap + [sent]
            current_wc = owc + swc
        else:
            current.append(sent)
            current_wc += swc

    if current:
        chunks.append(" ".join(current))
    return chunks


def find_tables(text: str) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Find all Markdown table blocks in text.
    Validates table structure and detects malformed tables.
    """
    valid_tables = []
    malformed_tables = []

    lines = text.split("\n")
    in_table = False
    table_lines = []
    table_start_char = 0
    char_offset = 0

    for line in lines:
        is_table_line = bool(re.match(r"^[ \t]*\|.+\|[ \t]*$", line))
        if is_table_line:
            if not in_table:
                in_table = True
                table_lines = [line]
                table_start_char = char_offset
            else:
                table_lines.append(line)
        else:
            if in_table:
                in_table = False
                table_end_char = char_offset
                table_text = "\n".join(table_lines)

                if len(table_lines) >= 3 and TABLE_SEP_RE.match(table_lines[1]):
                    header_cols = [c.strip() for c in table_lines[0].split("|")[1:-1]]
                    data_rows = [
                        [c.strip() for c in row.split("|")[1:-1]]
                        for row in table_lines[2:]
                    ]
                    valid_tables.append({
                        "table_text": table_text,
                        "start": table_start_char,
                        "end": table_end_char,
                        "header_row": header_cols,
                        "sep_row": table_lines[1],
                        "data_rows": data_rows,
                        "n_rows": len(data_rows),
                        "n_cols": len(header_cols),
                    })
                else:
                    malformed_tables.append({
                        "table_text": table_text,
                        "start": table_start_char,
                        "end": table_end_char,
                        "reason": "Missing separator row or fewer than 3 rows",
                    })
                table_lines = []
        char_offset += len(line) + 1

    if in_table:
        table_end_char = char_offset
        table_text = "\n".join(table_lines)
        if len(table_lines) >= 3 and TABLE_SEP_RE.match(table_lines[1]):
            header_cols = [c.strip() for c in table_lines[0].split("|")[1:-1]]
            data_rows = [
                [c.strip() for c in row.split("|")[1:-1]]
                for row in table_lines[2:]
            ]
            valid_tables.append({
                "table_text": table_text,
                "start": table_start_char,
                "end": table_end_char,
                "header_row": header_cols,
                "sep_row": table_lines[1],
                "data_rows": data_rows,
                "n_rows": len(data_rows),
                "n_cols": len(header_cols),
            })
        else:
            malformed_tables.append({
                "table_text": table_text,
                "start": table_start_char,
                "end": table_end_char,
                "reason": "Missing separator row or fewer than 3 rows (EOF)",
            })

    return valid_tables, malformed_tables


def split_table_rows(table_info: Dict[str, Any], max_words: int) -> List[str]:
    """Split a large table at row boundaries when exceeding max_words."""
    header_str = "| " + " | ".join(table_info["header_row"]) + " |"
    sep_str = table_info["sep_row"]
    data_rows = table_info["data_rows"]

    slices = []
    current_rows = []
    current_wc = word_count(header_str + "\n" + sep_str)

    for row in data_rows:
        row_str = "| " + " | ".join(row) + " |"
        row_wc = word_count(row_str)
        if current_wc + row_wc > max_words and current_rows:
            slice_text = header_str + "\n" + sep_str + "\n" + "\n".join(current_rows)
            slices.append(slice_text)
            current_rows = [row_str]
            current_wc = word_count(header_str + "\n" + sep_str) + row_wc
        else:
            current_rows.append(row_str)
            current_wc += row_wc

    if current_rows:
        slice_text = header_str + "\n" + sep_str + "\n" + "\n".join(current_rows)
        slices.append(slice_text)

    return slices


def find_nearest_caption(text: str, pos_start: int, pos_end: int, pattern: str, window: int = 500) -> Optional[str]:
    """Find nearest 'Table N' or 'Figure N' caption within `window` chars."""
    before_window = text[max(0, pos_start - window):pos_start]
    after_window = text[pos_end:min(len(text), pos_end + window)]

    before_matches = list(re.finditer(pattern, before_window, re.IGNORECASE))
    if before_matches:
        last_m = before_matches[-1]
        line = before_window[last_m.start():].split("\n")[0].strip()
        return line[:150]

    after_matches = list(re.finditer(pattern, after_window, re.IGNORECASE))
    if after_matches:
        first_m = after_matches[0]
        line = after_window[first_m.start():].split("\n")[0].strip()
        return line[:150]

    return None


def find_images(text: str) -> List[Dict[str, Any]]:
    """Return list of {alt, path, start, end}."""
    pattern = re.compile(r"!\[(.*?)\]\((.*?)\)")
    return [
        {"alt": m.group(1), "path": m.group(2), "start": m.start(), "end": m.end()}
        for m in pattern.finditer(text)
    ]


def validate_chunk(chunk: Dict[str, Any]):
    assert chunk["chunk_id"], "Missing chunk_id"
    assert chunk["parent_id"], "Missing parent_id"
    assert chunk["chunk_type"] in {"text", "table", "figure", "formula"}, f"Invalid chunk_type: {chunk['chunk_type']}"
    assert chunk["text"].strip(), f"Empty text in chunk {chunk['chunk_id']}"
    assert "char_len" in chunk
    assert "word_count" in chunk


def make_base(parent: Dict[str, Any], chunk_type: str, chunk_idx: List[int], text: str, slug: str) -> Dict[str, Any]:
    c_id = f"{slug}-{chunk_type}-{parent['parent_id']}-c{chunk_idx[0]:04d}" if chunk_type != "text" else f"{slug}-{parent['parent_id']}-c{chunk_idx[0]:04d}"
    min_p = parent.get("min_page_no") if parent.get("min_page_no") is not None else parent.get("page_start")
    max_p = parent.get("max_page_no") if parent.get("max_page_no") is not None else parent.get("page_end")
    min_pdf = parent.get("min_pdf_idx") if parent.get("min_pdf_idx") is not None else parent.get("pdf_page_start")
    max_pdf = parent.get("max_pdf_idx") if parent.get("max_pdf_idx") is not None else parent.get("pdf_page_end")
    chunk = {
        "chunk_id": c_id,
        "parent_id": parent["parent_id"],
        "slug": slug,
        "book": slug,
        "chunk_type": chunk_type,
        "chapter_no": parent.get("chapter_no"),
        "chapter_title": parent.get("chapter_title"),
        "min_page_no": min_p,
        "max_page_no": max_p,
        "min_pdf_idx": min_pdf,
        "max_pdf_idx": max_pdf,
        "page_start": min_p,
        "page_end": max_p,
        "pdf_page_start": min_pdf,
        "pdf_page_end": max_pdf,
        "section_title": parent.get("section_title", ""),
        "headings": parent.get("headings", []),
        "text": text.strip(),
        "char_len": len(text.strip()),
        "word_count": word_count(text),
    }
    validate_chunk(chunk)
    return chunk


def bump(chunk_idx: List[int]):
    chunk_idx[0] += 1


def build_table_chunks(parent_text: str, parent: Dict[str, Any], chunk_idx: List[int], slug: str, config: Any, llm: Any = None, table_cache: Optional[Dict[str, str]] = None) -> Tuple[List[Dict[str, Any]], List[Tuple[int, int]]]:
    cfg = config.raw if hasattr(config, "raw") else config
    max_words = cfg.get("TABLE_MAX_WORDS", 300)
    summary_prompt_tpl = cfg.get("TABLE_SUMMARY_PROMPT", "Summarize this table in one sentence: {table}")
    do_summary = cfg.get("TABLE_SUMMARY", False) and (llm is not None)

    valid_tables, _ = find_tables(parent_text)
    chunks = []
    skip_ranges = []

    for t_idx, t in enumerate(valid_tables):
        skip_ranges.append((t["start"], t["end"]))
        slices = split_table_rows(t, max_words)
        table_caption = find_nearest_caption(parent_text, t["start"], t["end"], r"(?:Table\s+\d+|TABLE\s+\d+)")

        for s_idx, slice_text in enumerate(slices):
            chunk = make_base(parent, "table", chunk_idx, slice_text, slug)
            bump(chunk_idx)

            summary = ""
            if do_summary:
                t_key = slice_text[:200]
                if table_cache and t_key in table_cache:
                    summary = table_cache[t_key]
                else:
                    try:
                        p = summary_prompt_tpl.replace("{table}", slice_text[:1000])
                        msg = [("human", p)]
                        summary = llm.invoke(msg).content.strip()
                        if table_cache is not None:
                            table_cache[t_key] = summary
                    except Exception as e:
                        print(f"      [warning] Table summary skipped: {e}")
                        summary = ""

            chunk["table_info"] = {
                "table_index": t_idx,
                "slice_index": s_idx,
                "total_slices": len(slices),
                "n_rows": t["n_rows"],
                "n_cols": t["n_cols"],
                "header": t["header_row"],
                "caption": table_caption,
                "summary": summary,
            }
            chunks.append(chunk)

    return chunks, skip_ranges


def build_figure_chunks(parent_text: str, parent: Dict[str, Any], chunk_idx: List[int], slug: str, figures_data: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], List[Tuple[int, int]]]:
    images_in_parent = find_images(parent_text)
    chunks = []
    skip_ranges = []

    for img in images_in_parent:
        skip_ranges.append((img["start"], img["end"]))
        fig_caption = find_nearest_caption(parent_text, img["start"], img["end"], r"(?:Figure\s+\d+|Fig\.\s*\d+)")

        vision_cap = ""
        for fd in figures_data:
            if Path(fd.get("image_path", "")).name == Path(img["path"]).name:
                vision_cap = fd.get("vision_caption", "")
                break

        lines = [f"Figure: {img['path']}"]
        if fig_caption:
            lines.append(f"Caption: {fig_caption}")
        if vision_cap:
            lines.append(f"Description: {vision_cap}")
        if img["alt"]:
            lines.append(f"Alt: {img['alt']}")

        fig_text = "\n".join(lines)
        chunk = make_base(parent, "figure", chunk_idx, fig_text, slug)
        bump(chunk_idx)

        fig_label = None
        if fig_caption:
            m = re.search(r"\b(?:Figure|Fig\.)\s+(\d+(?:\.\d+)?)", fig_caption, re.IGNORECASE)
            if m:
                fig_label = normalize_label(f"figure {m.group(1)}")

        chunk["figure_info"] = {
            "image_path": img["path"],
            "caption": fig_caption,
            "vision_caption": vision_cap,
            "alt": img["alt"],
            "label": fig_label,
        }
        chunks.append(chunk)

    return chunks, skip_ranges


PAGE_MARKER_RE = re.compile(r"<!--page:(\d+):pdf(\d+)-->")
PIC_TEXT_RE = re.compile(r"<!-- Start of picture text -->(.*?)<!-- End of picture text -->", re.S)


def _extract_parent_page_slice(parent_text: str, pdf_idx: Optional[int], p_page: Optional[int]) -> str:
    """Return only the text segment of a parent falling inside the target page marker."""
    if not parent_text:
        return ""
    matches = list(PAGE_MARKER_RE.finditer(parent_text))
    if not matches:
        return ""
    spans = []
    for i, m in enumerate(matches):
        m_page = int(m.group(1))
        m_pdf = int(m.group(2))
        start = m.start()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(parent_text)
        if (pdf_idx is not None and m_pdf == pdf_idx) or (pdf_idx is None and p_page is not None and m_page == p_page):
            spans.append(parent_text[start:end])
    return "\n".join(spans)


def _normalize_formula_alnum(text: str) -> str:
    cleaned = re.sub(r"</?(?:sup|sub)[^>]*>", "", text or "")
    cleaned = cleaned.replace("\u2212", "-").replace("\u2013", "-")
    return re.sub(r"[^a-z0-9αβγδεθλμπρστω∇]+", "", cleaned.lower())


def _formula_math_tokens(text: str) -> set:
    cleaned = re.sub(r"</?(?:sup|sub)[^>]*>", " ", text or "")
    cleaned = cleaned.replace("\u2212", "-").replace("\u2013", "-")
    return set(re.findall(r"[a-zα-ω∇∂]+|\d+\.\d+|[+\-*/=<>←→]\d*|\d+", cleaned.lower()))


def _char_ngrams(text: str, n: int = 4) -> set:
    if len(text) < n:
        return {text} if text else set()
    return {text[i:i + n] for i in range(len(text) - n + 1)}


def _formula_source_id(f_item: Dict[str, Any], slug: str, loc_idx: int) -> str:
    """Stable identifier tied to source location rather than text alone."""
    explicit = f_item.get("formula_id")
    if explicit:
        return str(explicit)
    p_page = f_item.get("printed_page")
    pdf_idx = f_item.get("page_idx")
    p_tok = str(p_page) if p_page is not None else "u"
    pdf_tok = str(pdf_idx) if pdf_idx is not None else "u"
    return f"{slug}-p{p_tok}-pdf{pdf_tok}-f{loc_idx:04d}"


def _parent_matches_formula_page(parent: Dict[str, Any], p_page: Any, pdf_idx: Any) -> bool:
    min_p = parent.get("min_page_no") if parent.get("min_page_no") is not None else parent.get("page_start")
    max_p = parent.get("max_page_no") if parent.get("max_page_no") is not None else parent.get("page_end")
    min_pdf = parent.get("min_pdf_idx") if parent.get("min_pdf_idx") is not None else parent.get("pdf_page_start")
    max_pdf = parent.get("max_pdf_idx") if parent.get("max_pdf_idx") is not None else parent.get("pdf_page_end")
    if min_pdf is not None and max_pdf is not None and pdf_idx is not None:
        return min_pdf <= pdf_idx <= max_pdf
    if min_p is not None and max_p is not None and p_page is not None:
        return min_p <= p_page <= max_p
    return False


def assign_formula_chunks(
    parents: List[Dict[str, Any]],
    formulas_data: List[Dict[str, Any]],
    slug: str = "book",
) -> Dict[str, List[Dict[str, Any]]]:
    """
    Assign each extracted formula instance to its single owning parent section.
    Resolves boundary/shared-page overlaps using page-slice markers and math/equation cues
    while preserving legitimate repeated formulas at distinct source locations.
    """
    assignments: Dict[str, List[Dict[str, Any]]] = {p["parent_id"]: [] for p in parents}
    seen_source_ids = set()

    for loc_idx, f_item in enumerate(formulas_data):
        p_page = f_item.get("printed_page")
        pdf_idx = f_item.get("page_idx")
        source_id = _formula_source_id(f_item, slug, loc_idx)
        if source_id in seen_source_ids:
            continue

        cands = [
            (order_idx, p)
            for order_idx, p in enumerate(parents)
            if _parent_matches_formula_page(p, p_page, pdf_idx)
        ]
        if not cands:
            continue

        f_copy = dict(f_item)
        f_copy["formula_id"] = source_id

        if len(cands) == 1:
            owner = cands[0][1]
            assignments[owner["parent_id"]].append(f_copy)
            seen_source_ids.add(source_id)
            continue

        eq_no = f_item.get("equation_number")
        ft_raw = f_item.get("formula_text") or ""
        ft_al = _normalize_formula_alnum(ft_raw)
        ft_ng = _char_ngrams(ft_al, 4)
        lines_al = [_normalize_formula_alnum(x) for x in f_item.get("formula_lines", []) if len(_normalize_formula_alnum(x)) >= 2]
        f_toks = {t for t in _formula_math_tokens(ft_raw) if len(t) >= 2}
        garbled = ("\ufffd" in ft_raw) or (len(ft_al) <= 6)

        scored = []
        for order_idx, p in cands:
            pslice = _extract_parent_page_slice(p.get("text", ""), pdf_idx, p_page)
            has_marker = bool(pslice)
            target = pslice if has_marker else p.get("text", "")
            t_al = _normalize_formula_alnum(target)
            pic_blocks = "\n".join(PIC_TEXT_RE.findall(target))
            pic_al = _normalize_formula_alnum(pic_blocks)
            t_toks = _formula_math_tokens(target)

            score = 0.0
            if has_marker:
                score += 100.0
            if eq_no and f"({eq_no})" in target:
                score += 50.0
            if len(ft_al) >= 3 and ft_al in t_al:
                score += 30.0
            if pic_al and ft_ng:
                score += 25.0 * (len(ft_ng & _char_ngrams(pic_al, 4)) / len(ft_ng))
            if lines_al:
                score += 20.0 * (sum(1 for ln in lines_al if ln in t_al) / len(lines_al))
            if ft_ng:
                score += 15.0 * (len(ft_ng & _char_ngrams(t_al, 4)) / len(ft_ng))
            if f_toks:
                score += 10.0 * (len(f_toks & t_toks) / len(f_toks))
            if pic_blocks and (garbled or not f_toks):
                score += 8.0
            scored.append((round(score, 4), -order_idx, p))

        scored.sort(key=lambda x: (x[0], x[1]), reverse=True)
        owner = scored[0][2]
        assignments[owner["parent_id"]].append(f_copy)
        seen_source_ids.add(source_id)

    return assignments


def build_formula_chunks(
    parent: Dict[str, Any],
    chunk_idx: List[int],
    slug: str,
    formulas_data: List[Dict[str, Any]],
    parent_text: str,
    assigned_formulas: Optional[List[Dict[str, Any]]] = None,
    seen_formula_ids: Optional[set] = None,
) -> List[Dict[str, Any]]:
    min_p = parent.get("min_page_no") if parent.get("min_page_no") is not None else parent.get("page_start")
    min_pdf = parent.get("min_pdf_idx") if parent.get("min_pdf_idx") is not None else parent.get("pdf_page_start")

    if assigned_formulas is not None:
        parent_formulas = assigned_formulas
    else:
        if min_p is None and min_pdf is None:
            return []
        parent_formulas = []
        for loc_idx, f in enumerate(formulas_data):
            p_page = f.get("printed_page")
            pdf_idx = f.get("page_idx")
            if not _parent_matches_formula_page(parent, p_page, pdf_idx):
                continue
            source_id = _formula_source_id(f, slug, loc_idx)
            if seen_formula_ids is not None:
                if source_id in seen_formula_ids:
                    continue
                seen_formula_ids.add(source_id)
            f_copy = dict(f)
            f_copy["formula_id"] = source_id
            parent_formulas.append(f_copy)

    chunks = []

    for loc_idx, f_item in enumerate(parent_formulas):
        f_text = f_item.get("formula_text") or "[Mathematical equation]"
        caption = f_item.get("formula_caption", "")
        f_lines = f_item.get("formula_lines", [])
        source_id = _formula_source_id(f_item, slug, loc_idx)

        full_f_text = f"Formula: {f_text}"
        if f_item.get("equation_number"):
            full_f_text += f" (Equation {f_item['equation_number']})"
        if caption:
            full_f_text += f"\nDescription: {caption}"

        chunk = make_base(parent, "formula", chunk_idx, full_f_text, slug)
        bump(chunk_idx)

        chunk["formula_source_id"] = source_id
        chunk["formula_info"] = {
            "formula_id": source_id,
            "equation_number": f_item.get("equation_number"),
            "formula_page": f_item.get("printed_page"),
            "formula_pdf_idx": f_item.get("page_idx"),
            "image_path": f_item.get("image_path"),
            "formula_caption": caption,
            "formula_text": f_text,
            "formula_lines": f_lines,
            "text_confidence": f_item.get("text_confidence", "low"),
            "extraction_method": f_item.get("extraction_method", "math_font_and_spatial_grouping"),
        }
        chunks.append(chunk)

    return chunks


def build_text_chunks(parent_text: str, parent: Dict[str, Any], chunk_idx: List[int], slug: str, config: Any, skip_ranges: List[Tuple[int, int]]) -> List[Dict[str, Any]]:
    cfg = config.raw if hasattr(config, "raw") else config
    chunk_words = cfg.get("CHUNK_WORDS", 200)
    overlap_pct = cfg.get("CHUNK_OVERLAP_PCT", 0.12)

    skip_ranges = sorted(skip_ranges)
    merged_ranges = []
    for s, e in skip_ranges:
        if merged_ranges and s <= merged_ranges[-1][1]:
            merged_ranges[-1] = (merged_ranges[-1][0], max(merged_ranges[-1][1], e))
        else:
            merged_ranges.append((s, e))

    prose_parts = []
    last_end = 0
    for s, e in merged_ranges:
        if s > last_end:
            prose_parts.append(parent_text[last_end:s])
        last_end = e
    if last_end < len(parent_text):
        prose_parts.append(parent_text[last_end:])

    clean_prose = re.sub(r"<!--page:\d+:pdf\d+-->\n?", "", "".join(prose_parts)).strip()
    if not clean_prose:
        return []

    slices = text_chunks(clean_prose, chunk_words, overlap_pct)
    chunks = []
    for s in slices:
        if s.strip():
            chunk = make_base(parent, "text", chunk_idx, s, slug)
            bump(chunk_idx)
            chunks.append(chunk)

    return chunks


def check_xrefs(chunks: List[Dict[str, Any]]) -> Tuple[int, int, List[str]]:
    targets = {}
    for c in chunks:
        book = c["slug"]
        fi = c.get("figure_info")
        if fi and fi.get("label"):
            targets[(book, fi["label"])] = c["chunk_id"]
        ti = c.get("table_info")
        if ti and ti.get("caption"):
            m = re.search(r"\b(?:Table\s+\d+|TABLE\s+\d+)", ti["caption"], re.IGNORECASE)
            if m:
                targets[(book, normalize_label(m.group(0)))] = c["chunk_id"]

    xref_patterns = [
        re.compile(r"\b(?:Figure|Fig\.)\s+(\d+(?:\.\d+)?)", re.IGNORECASE),
        re.compile(r"\b(?:Table|Tab\.)\s+(\d+(?:\.\d+)?)", re.IGNORECASE),
    ]

    found, resolved = 0, 0
    unresolved_examples = []

    for c in chunks:
        if c["chunk_type"] != "text":
            continue
        book = c["slug"]
        for pat in xref_patterns:
            for m in pat.finditer(c["text"]):
                found += 1
                norm = normalize_label(m.group(0))
                if (book, norm) in targets:
                    resolved += 1
                else:
                    if len(unresolved_examples) < 5:
                        unresolved_examples.append(f"'{m.group(0)}' in {c['chunk_id']}")

    return found, resolved, unresolved_examples
