"""
parent_child.py — Section parsing, parent block aggregation, and parent-child expansion.
"""

import re
from typing import Any, Dict, List, Optional, Tuple


PAGE_MARKER_RE = re.compile(r"<!--page:(\d+):pdf(\d+)-->")


def clean_passage_text(raw_text: str) -> str:
    """Strip page markers, image links, picture-comment wrappers, and HTML breaks."""
    if not raw_text:
        return ""
    clean_text = re.sub(r"<!--page:\d+:pdf\d+-->\n?", "", raw_text)
    clean_text = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", clean_text)
    clean_text = re.sub(r"<!--\s*(?:Start|End) of picture text\s*-->", "", clean_text, flags=re.IGNORECASE)
    clean_text = re.sub(r"<br\s*/?>", " ", clean_text, flags=re.IGNORECASE)
    clean_text = re.sub(r"[ \t]+", " ", clean_text)
    return re.sub(r"\n{3,}", "\n\n", clean_text).strip()


def page_range_from_content(content: str) -> Tuple[Optional[int], Optional[int], Optional[int], Optional[int]]:
    """Extract (min_page_no, max_page_no, min_pdf_idx, max_pdf_idx) from markers in content."""
    matches = PAGE_MARKER_RE.findall(content)
    if not matches:
        return None, None, None, None
    page_nos = [int(m[0]) for m in matches]
    pdf_idxs = [int(m[1]) for m in matches]
    return min(page_nos), max(page_nos), min(pdf_idxs), max(pdf_idxs)


def parse_sections(full_text: str) -> List[Dict[str, Any]]:
    """
    Split joined Markdown on headings, returning list of section dicts.
    Captures headings:
      # Part / Book Title
      ## Chapter
      ### Section (e.g. 1.1)
      #### Sub-section (e.g. 1.1.1)

    Preserves page markers (<!--page:P:pdfI-->) across section boundaries:
    - Page markers preceding a heading are kept with that heading.
    - Preamble text preceding the first heading is preserved.
    - If a section has no internal page markers, it inherits the active page.
    """
    heading_pattern = re.compile(
        r"^(#{1,4})\s+(.+?)$",
        re.MULTILINE,
    )
    matches = list(heading_pattern.finditer(full_text))

    if not matches:
        min_p, max_p, min_pdf, max_pdf = page_range_from_content(full_text)
        return [{
            "heading": "",
            "level": 0,
            "section_title": "",
            "headings_hierarchy": [],
            "content": full_text.strip(),
            "min_page_no": min_p,
            "max_page_no": max_p,
            "min_pdf_idx": min_pdf,
            "max_pdf_idx": max_pdf,
            "start": 0,
            "end": len(full_text),
        }]

    # Collect all page markers in full_text with their character offsets
    all_markers = []
    for m in PAGE_MARKER_RE.finditer(full_text):
        all_markers.append({
            "start": m.start(),
            "end": m.end(),
            "page_no": int(m.group(1)),
            "pdf_idx": int(m.group(2)),
            "tag": m.group(0),
        })

    def _active_marker_at(pos: int) -> Optional[Dict[str, Any]]:
        active = None
        for mk in all_markers:
            if mk["start"] <= pos:
                active = mk
            else:
                break
        return active

    # Adjust start of each heading: if immediately preceded by a page marker
    # (with only whitespace between the marker and the '#'), include the marker.
    adjusted_starts = []
    for i, m in enumerate(matches):
        start = m.start()
        prev_end = adjusted_starts[-1] if adjusted_starts else 0
        between = full_text[prev_end:start]
        marker_matches = list(PAGE_MARKER_RE.finditer(between))
        if marker_matches:
            last_mk = marker_matches[-1]
            trailing = between[last_mk.end():]
            if not trailing.strip():
                start = prev_end + last_mk.start()
        adjusted_starts.append(start)

    sections = []
    hierarchy = {}

    # Handle preamble before first heading if present
    if adjusted_starts[0] > 0:
        preamble_text = full_text[:adjusted_starts[0]].strip()
        if preamble_text:
            p_min, p_max, p_min_pdf, p_max_pdf = page_range_from_content(preamble_text)
            sections.append({
                "heading": "Preamble",
                "level": 1,
                "section_title": "Preamble",
                "headings_hierarchy": ["Preamble"],
                "content": preamble_text,
                "min_page_no": p_min,
                "max_page_no": p_max,
                "min_pdf_idx": p_min_pdf,
                "max_pdf_idx": p_max_pdf,
                "start": 0,
                "end": adjusted_starts[0],
            })

    for i, m in enumerate(matches):
        level = len(m.group(1))
        title = m.group(2).strip()
        start = adjusted_starts[i]
        end = adjusted_starts[i + 1] if i + 1 < len(adjusted_starts) else len(full_text)
        content = full_text[start:end].strip()

        # Extract page range from content
        p_min, p_max, p_min_pdf, p_max_pdf = page_range_from_content(content)

        # If no page marker is inside content, inherit active page at section start
        active_mk = _active_marker_at(start)
        if p_min is None and active_mk is not None:
            p_min = active_mk["page_no"]
            p_max = active_mk["page_no"]
            p_min_pdf = active_mk["pdf_idx"]
            p_max_pdf = active_mk["pdf_idx"]
            content = f"{active_mk['tag']}\n{content}"
        elif active_mk is not None and not content.startswith("<!--page:"):
            # Ensure the start marker is retained at the top of section content
            p_min = min(p_min, active_mk["page_no"])
            p_min_pdf = min(p_min_pdf, active_mk["pdf_idx"])
            content = f"{active_mk['tag']}\n{content}"

        hierarchy[level] = title
        hierarchy = {k: v for k, v in hierarchy.items() if k <= level}

        sections.append({
            "heading": title,
            "level": level,
            "section_title": title,
            "headings_hierarchy": list(hierarchy.values()),
            "content": content,
            "min_page_no": p_min,
            "max_page_no": p_max,
            "min_pdf_idx": p_min_pdf,
            "max_pdf_idx": p_max_pdf,
            "start": start,
            "end": end,
        })

    return sections


def chapter_for_page(pdf_idx: Optional[int], chapters: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """
    Look up chapter by physical zero-based PDF index (ch['start_page'] <= pdf_idx <= ch['end_page']).
    Chapter definitions use physical PDF page indices, NOT printed textbook page numbers.
    """
    if pdf_idx is None:
        return None
    return next((ch for ch in chapters if ch.get("start_page", 0) <= pdf_idx <= ch.get("end_page", 999999)), None)


def build_parents(sections: List[Dict[str, Any]], chapters: List[Dict[str, Any]], slug: str, config: Any) -> List[Dict[str, Any]]:
    """
    Merge/split sections into parent-sized chunks.
    Target: 150 - 700 words. Split on sentence boundaries if > 700 words.
    Merge small adjacent sections if < 150 words (same heading level).
    """
    cfg = config.raw if hasattr(config, "raw") else config
    max_words = cfg.get("PARENT_CHUNK_WORDS", 700)
    min_words = cfg.get("PARENT_MIN_WORDS", 150)

    parents = []
    pidx = 0

    def word_count(text: str) -> int:
        return len(text.split())

    def make_parent(p_id, text, sec, min_p, max_p, min_pdf, max_pdf, ch):
        return {
            "parent_id": p_id,
            "slug": slug,
            "book": slug,
            "section_title": sec.get("section_title", ""),
            "headings": sec.get("headings_hierarchy", []),
            "chapter_no": ch["no"] if ch else None,
            "chapter_title": ch.get("chapter_title", "") if ch else None,
            "min_page_no": min_p,
            "max_page_no": max_p,
            "min_pdf_idx": min_pdf,
            "max_pdf_idx": max_pdf,
            "page_start": min_p,
            "page_end": max_p,
            "pdf_page_start": min_pdf,
            "pdf_page_end": max_pdf,
            "word_count": word_count(text),
            "text": text,
        }

    merged_text = ""
    merged_sec = None
    merged_min_p, merged_max_p = None, None
    merged_min_pdf, merged_max_pdf = None, None

    for sec in sections:
        content = sec["content"]
        wc = word_count(content)
        min_p, max_p, min_pdf, max_pdf = page_range_from_content(content)
        if min_p is None:
            min_p = sec.get("min_page_no")
            max_p = sec.get("max_page_no")
            min_pdf = sec.get("min_pdf_idx")
            max_pdf = sec.get("max_pdf_idx")

        # Chapter assignment strictly uses physical PDF index min_pdf
        ch = chapter_for_page(min_pdf, chapters)

        if wc > max_words:
            if merged_text:
                m_ch = chapter_for_page(merged_min_pdf, chapters)
                parents.append(make_parent(
                    f"{slug}-parent-{pidx:04d}", merged_text, merged_sec,
                    merged_min_p, merged_max_p, merged_min_pdf, merged_max_pdf, m_ch,
                ))
                pidx += 1
                merged_text = ""

            sentences = re.split(r"(?<=[.?!])\s+", content)
            buf, buf_wc = [], 0
            for sent in sentences:
                swc = word_count(sent)
                if buf_wc + swc > max_words and buf:
                    ptext = " ".join(buf)
                    p_min_p, p_max_p, p_min_pdf, p_max_pdf = page_range_from_content(ptext)
                    parents.append(make_parent(
                        f"{slug}-parent-{pidx:04d}", ptext, sec,
                        p_min_p if p_min_p is not None else min_p,
                        p_max_p if p_max_p is not None else max_p,
                        p_min_pdf if p_min_pdf is not None else min_pdf,
                        p_max_pdf if p_max_pdf is not None else max_pdf,
                        ch,
                    ))
                    pidx += 1
                    buf, buf_wc = [sent], swc
                else:
                    buf.append(sent)
                    buf_wc += swc
            if buf:
                ptext = " ".join(buf)
                p_min_p, p_max_p, p_min_pdf, p_max_pdf = page_range_from_content(ptext)
                parents.append(make_parent(
                    f"{slug}-parent-{pidx:04d}", ptext, sec,
                    p_min_p if p_min_p is not None else min_p,
                    p_max_p if p_max_p is not None else max_p,
                    p_min_pdf if p_min_pdf is not None else min_pdf,
                    p_max_pdf if p_max_pdf is not None else max_pdf,
                    ch,
                ))
                pidx += 1

        elif wc < min_words:
            if not merged_text:
                merged_text = content
                merged_sec = sec
                merged_min_p, merged_max_p = min_p, max_p
                merged_min_pdf, merged_max_pdf = min_pdf, max_pdf
            else:
                combined_wc = word_count(merged_text) + wc
                if combined_wc <= max_words:
                    merged_text += "\n\n" + content
                    if max_p is not None:
                        merged_max_p = max_p
                    if max_pdf is not None:
                        merged_max_pdf = max_pdf
                else:
                    m_ch = chapter_for_page(merged_min_pdf, chapters)
                    parents.append(make_parent(
                        f"{slug}-parent-{pidx:04d}", merged_text, merged_sec,
                        merged_min_p, merged_max_p, merged_min_pdf, merged_max_pdf, m_ch,
                    ))
                    pidx += 1
                    merged_text = content
                    merged_sec = sec
                    merged_min_p, merged_max_p = min_p, max_p
                    merged_min_pdf, merged_max_pdf = min_pdf, max_pdf
        else:
            if merged_text:
                m_ch = chapter_for_page(merged_min_pdf, chapters)
                parents.append(make_parent(
                    f"{slug}-parent-{pidx:04d}", merged_text, merged_sec,
                    merged_min_p, merged_max_p, merged_min_pdf, merged_max_pdf, m_ch,
                ))
                pidx += 1
                merged_text = ""

            parents.append(make_parent(
                f"{slug}-parent-{pidx:04d}", content, sec,
                min_p, max_p, min_pdf, max_pdf, ch,
            ))
            pidx += 1

    if merged_text:
        m_ch = chapter_for_page(merged_min_pdf, chapters)
        parents.append(make_parent(
            f"{slug}-parent-{pidx:04d}", merged_text, merged_sec,
            merged_min_p, merged_max_p, merged_min_pdf, merged_max_pdf, m_ch,
        ))

    return parents



def expand_to_parents(
    top_children: List[Dict[str, Any]],
    parents_map: Dict[str, Dict[str, Any]],
    max_parents: int = 3,
    max_words: int = 2800,
) -> List[Dict[str, Any]]:
    """
    Expand retrieved child chunks into unique parent sections.
    Preserve source metadata at both top level and nested metadata level.
    """
    seen_parent_ids = set()
    parent_results = []
    total_words = 0

    for rank, child in enumerate(top_children, start=1):
        child_meta = child.get("metadata", {})
        if not isinstance(child_meta, dict):
            child_meta = {}

        pid = child.get("parent_id") or child_meta.get("parent_id")

        if not pid or pid in seen_parent_ids:
            continue

        parent = parents_map.get(pid)
        if not parent:
            continue

        raw_text = parent.get("text", "")
        clean_text = clean_passage_text(raw_text)
        p_wc = (
            len(clean_text.split())
            if raw_text
            else int(parent.get("word_count") or 0)
        )

        if parent_results and total_words + p_wc > max_words:
            break

        seen_parent_ids.add(pid)
        total_words += p_wc

        # Support both old and new page metadata schemas.
        p_min = parent.get("min_page_no")
        if p_min is None:
            p_min = parent.get("page_start")

        p_max = parent.get("max_page_no")
        if p_max is None:
            p_max = parent.get("page_end")

        pdf_min = parent.get("min_pdf_idx")
        if pdf_min is None:
            pdf_min = parent.get("pdf_page_start")

        pdf_max = parent.get("max_pdf_idx")
        if pdf_max is None:
            pdf_max = parent.get("pdf_page_end")

        # Recover section number from explicit heading text.
        section_title = parent.get("section_title", "")
        section_no = parent.get("section_no") or ""

        if not section_no:
            match = re.match(
                r"^[∗_*\s]*(\d+(?:\.\d+)+)\b",
                section_title
            )
            if match:
                section_no = match.group(1)

        headings = (
            parent.get("headings")
            or parent.get("contained_sections")
            or []
        )

        slug = parent.get("slug") or parent.get("book", "")

        # Normalize metadata.
        metadata = {
            "chunk_id": parent["parent_id"],
            "parent_id": parent["parent_id"],
            "chunk_type": "parent_section",
            "slug": slug,
            "book": slug,
            "chapter_no": parent.get(
                "chapter_no",
                child.get("chapter_no", child_meta.get("chapter_no"))
            ),
            "chapter_title": parent.get("chapter_title"),
            "section_no": section_no,
            "section_title": section_title,
            "section_path": parent.get("section_path", ""),
            "headings": headings,
            "min_page_no": p_min,
            "max_page_no": p_max,
            "page_start": p_min,
            "page_end": p_max,
            "min_pdf_idx": pdf_min,
            "max_pdf_idx": pdf_max,
            "word_count": p_wc,
        }

        # Keep metadata accessible at both levels (clean_text already stripped above).
        p_record = {
            **metadata,
            "chunk_id": parent["parent_id"],
            "parent_id": parent["parent_id"],
            "chunk_type": "parent_section",
            "text": clean_text,
            "metadata": metadata,
            "source_child_id": child.get("chunk_id"),
            "source_child_rank": child.get("rank", rank),
            "distance": child.get("distance"),
            "score": child.get("score"),
        }

        parent_results.append(p_record)

        if len(parent_results) >= max_parents:
            break

    return parent_results
