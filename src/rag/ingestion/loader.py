"""
loader.py — Document parsing, image captioning, formula detection, and extraction pipeline.
"""

import base64
import hashlib
import json
import re
import statistics
from pathlib import Path
from typing import Any, Dict, List, Optional

import pymupdf as fitz
import pymupdf4llm
from langchain_core.messages import HumanMessage

from src.rag.ingestion.cleaner import (
    get_chapters,
    page_citation_no,
    parse_figure_page_idx,
)
from src.rag.ingestion import math_repair as _math_repair


def file_sha256(path: Path | str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def img_hash(img_bytes: bytes) -> str:
    return hashlib.sha256(img_bytes).hexdigest()[:20]


def load_captions_cache(cache_path: Path) -> Dict[str, str]:
    if cache_path.exists():
        with open(cache_path, encoding="utf-8") as f:
            return json.load(f)
    return {}


def save_captions_cache(cache: Dict[str, str], cache_path: Path):
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with open(cache_path, "w", encoding="utf-8") as f:
        json.dump(cache, f, ensure_ascii=False)


def caption_bytes(llm: Any, img_bytes: bytes, prompt: str) -> str:
    """Caption raw image bytes with the vision model."""
    b64 = base64.b64encode(img_bytes).decode()
    msg = HumanMessage(content=[
        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
        {"type": "text", "text": prompt},
    ])
    return llm.invoke([msg]).content.strip()


def caption_file(llm: Any, img_path: Path | str, prompt: str, cache: Dict[str, str], cache_path: Path) -> str:
    """Caption an image file with caching by content hash."""
    with open(img_path, "rb") as f:
        data = f.read()
    key = img_hash(data)
    if key not in cache:
        print(f"      captioning {Path(img_path).name}...")
        try:
            cache[key] = caption_bytes(llm, data, prompt)
            save_captions_cache(cache, cache_path)
        except Exception as e:
            print(f"      [warning] Vision caption skipped ({type(e).__name__}): {e}")
            cache[key] = ""
    return cache[key]


def caption_missing_figures(
    config: Any,
    llm: Any,
    min_height: int = 120,
    max_consecutive_errors: int = 3,
) -> int:
    """
    Sequentially caption uncaptioned diagram/plot figures (one image at a time)
    in already-extracted JSON files, anchoring the vision prompt with section context
    and saving incrementally to captions.json.
    """
    from PIL import Image

    cfg = config.raw if hasattr(config, "raw") else config
    extracted_dir = Path(cfg["PATHS"]["extracted_dir"])
    chunks_path = Path(cfg["PATHS"]["chunks"])
    cache_path = Path(cfg["PATHS"]["captions"])
    cache = load_captions_cache(cache_path)

    # Identify figures without printed captions (and build section context map from chunks)
    uncaptioned_meta: Dict[str, Dict[str, Any]] = {}
    if chunks_path.exists():
        with open(chunks_path, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                c = json.loads(line)
                if c.get("chunk_type") != "figure":
                    continue
                fi = c.get("figure_info") or {}
                if not fi.get("caption"):
                    name = Path(fi.get("image_path", "")).name
                    if name:
                        uncaptioned_meta[name] = c

    base_prompt = cfg.get("FIGURE_PROMPT", "Describe this figure concisely.")
    total_updated = 0

    for efile in sorted(extracted_dir.glob("*.json")):
        with open(efile, "r", encoding="utf-8") as f:
            data = json.load(f)

        figures = data.get("figures", [])
        targets = []
        for fig in figures:
            img_path = Path(fig.get("image_path", ""))
            if not img_path.exists() or img_path.name not in uncaptioned_meta:
                continue
            with Image.open(img_path) as im:
                _, h = im.size
            if h >= min_height:
                targets.append(fig)

        print(f"  Sequential captioning for {len(targets)} uncaptioned figures (height >= {min_height}px) in {efile.name}...")
        consecutive_errors = 0
        updated_here = 0

        for idx, fig in enumerate(targets, start=1):
            if consecutive_errors >= max_consecutive_errors:
                print(f"  [abort] Stopping captioning after {consecutive_errors} consecutive errors.")
                break

            img_path = Path(fig["image_path"])
            c_meta = uncaptioned_meta.get(img_path.name, {})
            ch_title = c_meta.get("chapter_title") or ""
            sec_title = re.sub(r"[*_#]+", "", c_meta.get("section_title") or "").strip()
            ctx_hint = " > ".join([p for p in (data.get("book"), ch_title, sec_title) if p])
            prompt = f"Context: {ctx_hint}\n{base_prompt}" if ctx_hint else base_prompt

            cap = caption_file(llm, img_path, prompt, cache, cache_path)
            if cap:
                consecutive_errors = 0
                if fig.get("vision_caption") != cap:
                    fig["vision_caption"] = cap
                    updated_here += 1
                print(f"    [{idx}/{len(targets)}] {img_path.name}: {cap[:90].replace(chr(10), ' ')}...")
            else:
                consecutive_errors += 1

        if updated_here > 0:
            with open(efile, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
            total_updated += updated_here

    print(f"  Sequential captioning complete. Updated {total_updated} figure records.")
    return total_updated


# ---------------------------------------------------------------------------
# Formula detection & extraction
# ---------------------------------------------------------------------------

MATH_FONTS = {
    "cmsy", "cmex", "cmmi", "symbol", "mtsy", "msbm", "msam", "esint",
    "mathit", "mathbf", "mathtt", "eulervm",
}


def _span_is_math(span: Dict[str, Any]) -> bool:
    """Heuristic: identify spans using common TeX/math font families."""
    font = span.get("font", "").lower().replace("-", "").replace(" ", "")
    return any(name in font for name in MATH_FONTS)


def _rect_union(rects: List[Any]) -> Any:
    rects = [fitz.Rect(r) for r in rects]
    if not rects:
        return fitz.Rect()
    result = rects[0]
    for rect in rects[1:]:
        result |= rect
    return result


def _vertical_overlap_ratio(a: Any, b: Any) -> float:
    overlap = max(0.0, min(a.y1, b.y1) - max(a.y0, b.y0))
    denom = max(1.0, min(a.height, b.height))
    return overlap / denom


def detect_formula_regions(page: Any, min_ratio: float = 0.4, min_chars: int = 4) -> List[Dict[str, Any]]:
    """
    Detect display equations from math-qualified PDF text lines.
    PyMuPDF often splits one displayed equation into several text blocks:
    integral glyphs, main expression, and equation number are merged geometrically.
    """
    blocks = page.get_text("dict", flags=0).get("blocks", [])
    candidates = []
    cmex_fragments = []
    number_candidates = []

    for block in blocks:
        if block.get("type") != 0:
            continue

        for line in block.get("lines", []):
            spans = [span for span in line.get("spans", []) if span.get("text", "").strip()]
            if not spans:
                continue

            total_chars = 0
            math_chars = 0
            parts = []
            rects = []

            for span in spans:
                text = span.get("text", "").strip()
                span_rect = fitz.Rect(span["bbox"])
                rects.append(span_rect)

                compact = re.sub(r"\s+", "", text)
                number_match = re.fullmatch(r"\(?(\d{1,2}\.\d{1,3})\)?", compact)
                if number_match:
                    number_candidates.append({
                        "rect": span_rect,
                        "equation_number": number_match.group(1),
                    })
                    continue

                total_chars += len(text)
                if _span_is_math(span):
                    math_chars += len(text)
                parts.append(text)

            if not total_chars:
                continue

            rect = _rect_union(rects)
            has_cmex = any("cmex" in span.get("font", "").lower().replace("-", "").replace(" ", "") for span in spans)
            qualified = total_chars >= min_chars and (math_chars / max(total_chars, 1) >= min_ratio)

            if has_cmex and not qualified:
                cmex_fragments.append({"rect": rect, "text": " ".join(parts).strip()})

            if qualified and rect.x0 >= page.rect.x0 + 35:
                candidates.append({
                    "rect": rect,
                    "text": " ".join(parts).strip(),
                    "math_chars": math_chars,
                })

    if not candidates:
        return []

    # Merge line fragments that occupy the same visual equation band
    components = []
    for candidate in sorted(candidates, key=lambda item: (item["rect"].y0, item["rect"].x0)):
        rect = candidate["rect"]
        matched = []

        for index, component in enumerate(components):
            current = component["rect"]
            overlap = _vertical_overlap_ratio(current, rect)
            center_distance = abs((current.y0 + current.y1) / 2 - (rect.y0 + rect.y1) / 2)
            horizontal_gap = max(current.x0 - rect.x1, rect.x0 - current.x1, 0)
            vertical_gap = rect.y0 - current.y1
            aligned_next_line = (-5.0 <= vertical_gap <= 8.0 and abs(current.x0 - rect.x0) <= 65.0)

            if (
                (overlap >= 0.10 and horizontal_gap <= 55.0)
                or (center_distance <= 13.0 and horizontal_gap <= 55.0)
                or aligned_next_line
            ):
                matched.append(index)

        if not matched:
            components.append({"rect": fitz.Rect(rect), "parts": [candidate]})
        else:
            first = matched[0]
            components[first]["rect"] |= rect
            components[first]["parts"].append(candidate)
            for index in reversed(matched[1:]):
                components[first]["rect"] |= components[index]["rect"]
                components[first]["parts"].extend(components[index]["parts"])
                components.pop(index)

    # Attach isolated tall integral/delimiter glyphs to nearest formula component
    for fragment in cmex_fragments:
        fr = fragment["rect"]
        options = []
        for component_index, component in enumerate(components):
            cr = component["rect"]
            vertical_distance = max(cr.y0 - fr.y1, fr.y0 - cr.y1, 0)
            horizontal_distance = max(cr.x0 - fr.x1, fr.x0 - cr.x1, 0)
            if vertical_distance <= 14.0 and horizontal_distance <= 18.0:
                options.append((vertical_distance + horizontal_distance, component_index))
        if options:
            _, best_index = min(options)
            components[best_index]["rect"] |= fr
            components[best_index]["parts"].append(fragment)

    # Equation labels attached to nearest eligible component
    assignments = {}
    for candidate in number_candidates:
        nr = candidate["rect"]
        options = []
        for component_index, component in enumerate(components):
            rect = component["rect"]
            overlap = _vertical_overlap_ratio(rect, nr)
            center_distance = abs((rect.y0 + rect.y1) / 2 - (nr.y0 + nr.y1) / 2)
            if (overlap >= 0.10 or center_distance <= 12.0) and nr.x0 >= rect.x0 + rect.width * 0.45:
                options.append((center_distance, component_index))
        if options:
            _, best_index = min(options)
            assignments[best_index] = candidate

    results = []
    for index, component in enumerate(components):
        rect = fitz.Rect(component["rect"])
        label = assignments.get(index)
        equation_number = label["equation_number"] if label else None
        if label:
            rect |= label["rect"]

        rows = []
        for part in sorted(component["parts"], key=lambda item: ((item["rect"].y0 + item["rect"].y1) / 2, item["rect"].x0)):
            center_y = (part["rect"].y0 + part["rect"].y1) / 2
            row = next((existing for existing in reversed(rows) if abs(existing["center_y"] - center_y) <= 14.0), None)
            if row is None:
                rows.append({"center_y": center_y, "parts": [part]})
            else:
                row["parts"].append(part)
                row["center_y"] = statistics.median((item["rect"].y0 + item["rect"].y1) / 2 for item in row["parts"])

        formula_lines = []
        for row in sorted(rows, key=lambda item: item["center_y"]):
            ordered_parts = sorted(row["parts"], key=lambda item: item["rect"].x0)
            line_text = " ".join(part["text"] for part in ordered_parts if part["text"]).strip()
            if line_text:
                formula_lines.append(line_text)

        text = "\n".join(line for line in formula_lines if line.strip())
        if equation_number:
            text = f"{text} ({equation_number})"

        results.append({
            "rect": rect,
            "text": text or "[Image-based mathematical equation]",
            "formula_lines": formula_lines,
            "equation_number": equation_number,
            "text_confidence": "low" if "\ufffd" in text else "medium",
        })

    return sorted(results, key=lambda item: (item["rect"].y0, item["rect"].x0))


def render_region(page: Any, rect: Any, dpi: int, padding: int = 5) -> bytes:
    """Render a bounding-box region of a page as PNG bytes."""
    pr = page.rect
    padded = fitz.Rect(
        max(rect.x0 - padding, 0), max(rect.y0 - padding, 0),
        min(rect.x1 + padding, pr.width), min(rect.y1 + padding, pr.height),
    )
    return page.get_pixmap(matrix=fitz.Matrix(dpi / 72, dpi / 72), clip=padded).tobytes("png")


def process_pdf(pdf_path: Path, config: Any, llm: Any = None, cache: Optional[Dict[str, str]] = None, cache_path: Optional[Path] = None, force: bool = False):
    """Straightforward linear PDF extraction pipeline."""
    cfg = config.raw if hasattr(config, "raw") else config
    slug = pdf_path.stem
    book = cfg.get("BOOKS", {}).get(slug, slug.replace("-", " ").replace("_", " ").title())

    extracted_dir = Path(cfg["PATHS"]["extracted_dir"])
    img_base = Path(cfg["PATHS"]["images_dir"])
    formula_base = Path(cfg["PATHS"].get("formulas_dir", "data/formulas"))
    img_dir = img_base / slug
    formula_dir = formula_base / slug
    img_dir.mkdir(parents=True, exist_ok=True)
    formula_dir.mkdir(parents=True, exist_ok=True)
    extracted_dir.mkdir(parents=True, exist_ok=True)

    if cache_path is None:
        cache_path = Path(cfg["PATHS"]["captions"])
    if cache is None:
        cache = load_captions_cache(cache_path)

    out_path = extracted_dir / f"{slug}.json"
    file_hash = file_sha256(pdf_path)

    if out_path.exists() and not force:
        with open(out_path, encoding="utf-8") as f:
            existing = json.load(f)
        if (
            existing.get("hash") == file_hash
            and existing.get("chapters")
            and len(existing["chapters"]) >= 10
        ):
            print(f"  [skip] {slug} — already extracted with valid chapters")
            return

    print(f"  Extracting: {pdf_path.name}")

    # Remove stale generated images on fresh run
    for stale in img_dir.iterdir():
        if stale.is_file() and stale.suffix.lower() in {".png", ".jpg", ".jpeg"}:
            stale.unlink()
    for stale in formula_dir.glob("*.png"):
        stale.unlink()

    doc = fitz.open(str(pdf_path))

    # API self-check
    sample = pymupdf4llm.to_markdown(doc, pages=[0], page_chunks=True)
    if sample and isinstance(sample[0], dict):
        print(f"    pymupdf4llm page dict keys: {list(sample[0].keys())}")
    else:
        raise RuntimeError(
            f"Unexpected pymupdf4llm output format: {type(sample[0])}. "
            "Check installed version and update text extraction below."
        )

    chapters = get_chapters(doc)
    print(f"    Chapters detected: {len(chapters)}")
    for ch in chapters:
        print(f"      Ch {ch['no']:2d}: {ch['title']} (pages {ch['start_page']} to {ch['end_page']})")

    _, used_label = page_citation_no(doc[0], 0, slug)
    print(
        f"    Page labels: {'YES — using embedded numeric labels' if used_label else ('NO — using Sutton & Barto printed-page offset' if slug == 'SuttonBartoIPRLBook2ndEd' else 'NO — using 1-indexed PDF page')}"
    )

    pdf_cfg = cfg.get("PDF", {})
    pages_md = pymupdf4llm.to_markdown(
        doc,
        page_chunks=True,
        header=pdf_cfg.get("header", False),
        footer=pdf_cfg.get("footer", False),
        write_images=True,
        image_path=str(img_dir),
        image_format=pdf_cfg.get("image_format", "png"),
        dpi=pdf_cfg.get("dpi", 150),
        image_size_limit=pdf_cfg.get("image_size_limit", 0.05),
    )

    pages = []
    for pg_idx, item in enumerate(pages_md):
        text = item.get("text", "") if isinstance(item, dict) else str(item)
        page_obj = doc[pg_idx] if pg_idx < doc.page_count else None
        if page_obj:
            cite_no, _ = page_citation_no(page_obj, pg_idx, slug)
        else:
            cite_no = pg_idx + 1

        marker = f"<!--page:{cite_no}:pdf{pg_idx}-->"
        if not text.startswith("<!--page:"):
            marked_text = f"{marker}\n{text}"
        else:
            marked_text = text

        pages.append({
            "page_idx": pg_idx,
            "pdf_page": pg_idx + 1,
            "page_no": cite_no,
            "min_page_no": cite_no,
            "max_page_no": cite_no,
            "min_pdf_idx": pg_idx,
            "max_pdf_idx": pg_idx,
            "text": marked_text,
        })

    # --- Math repair pass: fix CMEX10/CMSY TeX font artifacts and inline prose ---
    do_repair = cfg.get("REPAIR_FORMULAS", True)
    use_vision_repair = cfg.get("REPAIR_FORMULAS_VISION", False)
    if do_repair:
        repair_cache_path = extracted_dir / f"{slug}_math_vision_cache.json"
        vision_cache = _math_repair.load_vision_cache(repair_cache_path) if use_vision_repair else {}
        total_det2d = 0
        total_vision = 0
        print(f"    Applying math font repair (vision={use_vision_repair})...")
        for pg_idx, page_rec in enumerate(pages):
            raw_md = page_rec["text"]
            repaired, stats = _math_repair.repair_page_markdown(
                doc,
                pg_idx,
                raw_md,
                root_dir=extracted_dir.parent,
                vision_cache=vision_cache,
                cache_path=repair_cache_path if use_vision_repair else None,
                use_vision=use_vision_repair,
                font_tables=None,
            )
            pages[pg_idx]["text"] = repaired
            total_det2d += stats.get("det_2d_repairs", 0)
            total_vision += stats.get("vision_repairs", 0)
        if use_vision_repair:
            _math_repair.save_vision_cache(vision_cache, repair_cache_path)
        print(f"    Math repair done: {total_det2d} det2d + {total_vision} vision repairs.")

    figures = []
    fig_ext = pdf_cfg.get("image_format", "png")
    fig_files = sorted(img_dir.glob(f"*.{fig_ext}"))
    do_caption = cfg.get("CAPTION_FIGURES", False) and (llm is not None)
    min_height = int(cfg.get("CAPTION_MIN_HEIGHT", 0) or 0)
    consecutive_errors = 0

    if do_caption:
        print(f"    Processing & captioning {len(fig_files)} figure(s) (min_height={min_height})...")
    else:
        print(f"    Registering {len(fig_files)} figure image(s)...")

    for fig_path in fig_files:
        pg_idx = parse_figure_page_idx(fig_path.name, fig_ext=fig_ext, max_pages=doc.page_count)
        if pg_idx is None:
            continue

        cap = ""
        try:
            fig_key = img_hash(fig_path.read_bytes())
        except Exception:
            fig_key = ""
        # Always preserve already-cached captions in captions.json regardless of min_height
        if cfg.get("CAPTION_FIGURES", False) and fig_key and fig_key in cache and cache[fig_key]:
            cap = cache[fig_key]
        elif do_caption and consecutive_errors < 2:
            height_ok = True
            if min_height > 0:
                try:
                    from PIL import Image
                    with Image.open(fig_path) as im:
                        height_ok = im.size[1] >= min_height
                except Exception:
                    height_ok = True
            if height_ok:
                figure_prompt = cfg.get("FIGURE_PROMPT", "Describe this figure.")
                cap = caption_file(llm, fig_path, figure_prompt, cache, cache_path)
                if not cap:
                    consecutive_errors += 1
                else:
                    consecutive_errors = 0

        page_obj = doc[pg_idx] if pg_idx < doc.page_count else None
        fig_cite_no, _ = page_citation_no(page_obj, pg_idx, slug) if page_obj else (pg_idx + 1, False)

        figures.append({
            "page_idx": pg_idx,
            "pdf_page": pg_idx + 1,
            "printed_page": fig_cite_no,
            "min_page_no": fig_cite_no,
            "max_page_no": fig_cite_no,
            "min_pdf_idx": pg_idx,
            "max_pdf_idx": pg_idx,
            "page_start": fig_cite_no,
            "page_end": fig_cite_no,
            "pdf_page_start": pg_idx,
            "pdf_page_end": pg_idx,
            "image_path": str(fig_path),
            "vision_caption": cap,
        })

    formulas = []
    if cfg.get("CAPTURE_FORMULAS", True):
        min_ratio = cfg.get("FORMULA_MIN_MATH_RATIO", 0.4)
        f_dpi = cfg.get("FORMULA_DPI", 200)
        formula_prompt = cfg.get("FORMULA_PROMPT", "Describe this formula.")
        do_formula_caption = cfg.get("CAPTION_FORMULAS", False) and (llm is not None)
        f_counter = 0
        formula_consecutive_errors = 0
        seen_page_hashes = {}

        print("    Detecting formulas via font analysis and extracting formula text...")
        for pg_idx in range(doc.page_count):
            page = doc[pg_idx]
            pg_font_tables: Optional[Dict[str, Dict]] = None
            detected = detect_formula_regions(page, min_ratio)
            for item in detected:
                rect = item["rect"]
                f_text = item["text"]
                # Repair formula_text using deterministic 2D TeX reconstruction
                if do_repair and ("\ufffd" in f_text or any(ord(c) < 32 for c in f_text) or "7→" in f_text):
                    if pg_font_tables is None:
                        pg_font_tables = _math_repair.parse_font_encoding_map(doc, page)
                    repaired_ft = _math_repair.reconstruct_region_2d(doc, page, rect, pg_font_tables)
                    if repaired_ft:
                        f_text = repaired_ft
                img_bytes = render_region(page, rect, f_dpi, padding=8)
                h_key = img_hash(img_bytes)

                page_key = (pg_idx, h_key)
                if page_key in seen_page_hashes:
                    continue
                seen_page_hashes[page_key] = True

                img_name = f"{slug}-formula-{f_counter:04d}.png"
                img_path = formula_dir / img_name
                img_path.parent.mkdir(parents=True, exist_ok=True)
                img_path.write_bytes(img_bytes)

                cap = ""
                if do_formula_caption and formula_consecutive_errors < 2:
                    if h_key in cache:
                        cap = cache[h_key]
                    else:
                        try:
                            cap = caption_bytes(llm, img_bytes, formula_prompt)
                            cache[h_key] = cap
                            save_captions_cache(cache, cache_path)
                            formula_consecutive_errors = 0
                        except Exception as e:
                            print(f"      [warning] Formula caption skipped: {e}")
                            formula_consecutive_errors += 1
                            cache[h_key] = ""

                chapter = next((ch for ch in chapters if ch.get("start_page", 0) <= pg_idx <= ch.get("end_page", -1)), None)
                printed_page, _ = page_citation_no(page, pg_idx, slug)

                formulas.append({
                    "formula_id": f"{slug}-p{printed_page}-f{f_counter:04d}",
                    "page_idx": pg_idx,
                    "pdf_page": pg_idx + 1,
                    "printed_page": printed_page,
                    "min_page_no": printed_page,
                    "max_page_no": printed_page,
                    "min_pdf_idx": pg_idx,
                    "max_pdf_idx": pg_idx,
                    "page_start": printed_page,
                    "page_end": printed_page,
                    "pdf_page_start": pg_idx,
                    "pdf_page_end": pg_idx,
                    "chapter_no": chapter.get("no") if chapter else None,
                    "chapter_title": chapter.get("chapter_title") if chapter else None,
                    "equation_number": item.get("equation_number"),
                    "image_path": str(img_path),
                    "formula_caption": cap,
                    "formula_text": f_text,
                    "formula_lines": item.get("formula_lines", []),
                    "text_confidence": item.get("text_confidence", "low"),
                    "extraction_method": "math_font_and_spatial_grouping",
                })
                f_counter += 1
        print(f"    Formula regions grouped and saved (not semantically verified): {len(formulas)}")

    result = {
        "hash": file_hash,
        "book": book,
        "slug": slug,
        "source_file": pdf_path.name,
        "has_page_labels": used_label,
        "chapters": chapters,
        "pages": pages,
        "figures": figures,
        "formulas": formulas,
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    print(f"    Saved: {len(pages)} pages, {len(figures)} figures, {len(formulas)} formulas -> {out_path}")
    if llm is not None:
        _unload_ollama_model(cfg)


def _unload_ollama_model(cfg: Dict[str, Any]) -> None:
    """Release cached Ollama model weights after ingestion so downstream indexing has full CPU RAM."""
    model = cfg.get("LLM_MODEL")
    host = (cfg.get("OLLAMA_HOST") or "http://localhost:11434").rstrip("/")
    if not model:
        return
    try:
        import urllib.request
        req = urllib.request.Request(
            f"{host}/api/generate",
            data=json.dumps({"model": model, "keep_alive": 0}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=3):
            pass
    except Exception:
        pass
