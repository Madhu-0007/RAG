"""
cleaner.py — Title normalization, chapter/TOC parsing, citation mapping, and figure parsing.
"""

import re
from typing import Any, Dict, List, Optional, Tuple

NON_CHAPTER_RE = re.compile(
    r"^(?:preface|series forward|forward|foreword|summary of notation|contents|"
    r"references|bibliography|index|appendix|about the author|title page)\b",
    re.IGNORECASE,
)

SPLIT_TITLE_FIXES = [
    (r"\bMo\s+nte\b", "Monte"),
    (r"\bDy\s+namic\b", "Dynamic"),
    (r"\bFin\s+ite\b", "Finite"),
    (r"\bMu\s+lti\b", "Multi"),
    (r"\bTemf?\s+poral\b", "Temporal"),
    (r"\bElig\s+ibility\b", "Eligibility"),
    (r"\bPla\s+nning\b", "Planning"),
    (r"\bOn\s+-policy\b", "On-policy"),
    (r"\bOff\s+f-policy\b", "Off-policy"),
    (r"\bPol\s+icy\b", "Policy"),
    (r"\bPsy\s+chology\b", "Psychology"),
    (r"\bNe\s+uroscience\b", "Neuroscience"),
    (r"\bAp\s+plications\b", "Applications"),
]


def clean_title(s: str) -> str:
    """
    Normalize titles:
    - Replace unicode ligatures (ff, fi, fl) and quotation marks
    - Strip bold, italic, and underline markdown artifacts
    - Remove HTML <br> tags and dot leaders (. . . . . .)
    - Fix word breaks (e.g. 'Mo nte Carlo Methods' -> 'Monte Carlo Methods')
    - Normalize whitespace
    """
    if not s:
        return ""
    s = s.replace("\ufb00", "ff").replace("\ufb01", "fi").replace("\ufb02", "fl")
    s = s.replace("\ufb03", "ffi").replace("\ufb04", "ffl")
    s = s.replace("\u2013", "-").replace("\u2014", "--")
    s = s.replace("\u2018", "'").replace("\u2019", "'")
    s = s.replace("\u201c", '"').replace("\u201d", '"')
    s = s.replace("**", "").replace("*", "").replace("_", "")
    s = re.sub(r"<br\s*/?>", " ", s, flags=re.IGNORECASE)
    s = re.sub(r"(?:\s*\.\s*){3,}", " ", s)
    for pat, repl in SPLIT_TITLE_FIXES:
        s = re.sub(pat, repl, s, flags=re.IGNORECASE)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def extract_chapters_from_printed_toc(doc: Any) -> List[Dict[str, Any]]:
    """
    Extract chapter definitions from the printed Table of Contents pages
    when built-in doc.get_toc() is empty.
    Handles both multi-line and single-line chapter rows.
    """
    toc_pages = []
    for p_idx in range(min(15, len(doc))):
        text = doc[p_idx].get_text()
        first_lines = [l.strip().lower() for l in text.splitlines()[:5] if l.strip()]
        if any("contents" in l for l in first_lines):
            toc_pages.append(p_idx)

    if not toc_pages:
        return []

    # Sutton & Barto: printed page 1 is PDF index 14
    offset = 13
    chapters = []
    seen = set()

    for p_idx in toc_pages:
        lines = [l.strip() for l in doc[p_idx].get_text().splitlines() if l.strip()]
        i = 0
        while i < len(lines):
            line = lines[i]
            m = re.match(r"^(\d{1,2})(?:\s+([A-Za-z\-].*))?$", line)
            if m:
                ch_num = int(m.group(1))
                if 1 <= ch_num <= 20 and ch_num not in seen:
                    raw_title = m.group(2) or ""
                    p_no = None

                    if not raw_title and i + 1 < len(lines):
                        next_l = lines[i + 1]
                        if not re.match(r"^(?:CONTENTS|Part|[I|V|X]+|\d+\.\d+)\b", next_l, re.IGNORECASE):
                            raw_title = next_l
                            if i + 2 < len(lines) and re.match(r"^\d{1,3}$", lines[i + 2]):
                                p_no = int(lines[i + 2])
                    else:
                        if i + 1 < len(lines) and re.match(r"^\d{1,3}$", lines[i + 1]):
                            p_no = int(lines[i + 1])

                    if raw_title and p_no:
                        seen.add(ch_num)
                        c_title = clean_title(raw_title)
                        chapters.append({
                            "no": ch_num,
                            "title": f"Chapter {ch_num}: {c_title}",
                            "chapter_title": c_title,
                            "printed_page": p_no,
                            "start_page": p_no + offset,
                        })
            i += 1

    return sorted(chapters, key=lambda c: c["no"])


def get_chapters(doc: Any) -> List[Dict[str, Any]]:
    """
    Build chapter list:
    1. Prefer PDF's built-in table of contents (doc.get_toc()).
    2. Fallback: Parse printed Table of Contents.
    3. Fallback: Scan actual chapter headings in text.
    Exclude entries such as Preface, References and Appendix.
    Ensure chapter start and end pages are correct.
    """
    # 1. Prefer PDF's built-in TOC
    toc = doc.get_toc()
    if toc:
        level1 = [(title, pg - 1) for lv, title, pg in toc if lv == 1]
        valid_toc = []
        for title, start in level1:
            c_title = clean_title(title)
            if NON_CHAPTER_RE.search(c_title):
                continue
            m = re.search(r"\b(?:Chapter\s+)?(\d+)\b", c_title, re.IGNORECASE)
            if m:
                no = int(m.group(1))
                clean_name = re.sub(r"^Chapter\s+\d+[:\s–—-]+", "", c_title, flags=re.IGNORECASE).strip()
                valid_toc.append({
                    "no": no,
                    "title": f"Chapter {no}: {clean_name}" if clean_name else f"Chapter {no}",
                    "chapter_title": clean_name or f"Chapter {no}",
                    "start_page": start,
                })
        if valid_toc:
            valid_toc.sort(key=lambda c: c["no"])
            for i in range(len(valid_toc) - 1):
                valid_toc[i]["end_page"] = valid_toc[i + 1]["start_page"] - 1
            valid_toc[-1]["end_page"] = doc.page_count - 1
            return valid_toc

    # 2. Fallback: Parse printed TOC
    chapters = extract_chapters_from_printed_toc(doc)
    if chapters and len(chapters) >= 5:
        for i in range(len(chapters) - 1):
            chapters[i]["end_page"] = chapters[i + 1]["start_page"] - 1
        last_ch_start = chapters[-1]["start_page"]
        for pg_idx in range(last_ch_start, len(doc)):
            txt = doc[pg_idx].get_text()
            if re.search(r"^(?:References|Bibliography|Index)\s*$", txt, re.MULTILINE | re.IGNORECASE):
                chapters[-1]["end_page"] = pg_idx - 1
                break
        else:
            chapters[-1]["end_page"] = len(doc) - 1
        return chapters

    # 3. Fallback: Strict scan of actual chapter headings on page text
    chapters, seen = [], set()
    expected_next = 1

    for pg_idx in range(doc.page_count):
        text = doc[pg_idx].get_text()
        lines = [l.strip() for l in text.splitlines() if l.strip()]
        for idx, line in enumerate(lines):
            m = re.match(r"^Chapter\s+(\d+)\s*$", line, re.IGNORECASE)
            m_inline = re.match(r"^Chapter\s+(\d+)[:\s–—-]+([A-Za-z].*)$", line, re.IGNORECASE)

            ch_num = None
            ch_title = ""
            if m:
                ch_num = int(m.group(1))
                if idx + 1 < len(lines):
                    next_l = lines[idx + 1]
                    if not re.match(r"^(?:Part|Chapter|[0-9]|\bSection\b)", next_l, re.IGNORECASE):
                        ch_title = clean_title(next_l)
            elif m_inline:
                ch_num = int(m_inline.group(1))
                ch_title = clean_title(m_inline.group(2))

            if ch_num is not None and ch_num == expected_next and ch_num not in seen:
                seen.add(ch_num)
                expected_next += 1
                full_title = f"Chapter {ch_num}: {ch_title}" if ch_title else f"Chapter {ch_num}"
                chapters.append({
                    "no": ch_num,
                    "title": full_title,
                    "chapter_title": ch_title or f"Chapter {ch_num}",
                    "start_page": pg_idx,
                    "end_page": doc.page_count - 1,
                })
                break

    for i in range(len(chapters) - 1):
        chapters[i]["end_page"] = chapters[i + 1]["start_page"] - 1

    if chapters:
        last_ch_start = chapters[-1]["start_page"]
        for pg_idx in range(last_ch_start, len(doc)):
            txt = doc[pg_idx].get_text()
            if re.search(r"^(?:References|Bibliography|Index)\s*$", txt, re.MULTILINE | re.IGNORECASE):
                chapters[-1]["end_page"] = pg_idx - 1
                break
        return chapters

    return [{"no": 0, "title": "Front matter", "start_page": 0, "end_page": doc.page_count - 1}]


def page_citation_no(page: Any, pdf_idx: int, book_slug: Optional[str] = None) -> Tuple[int, bool]:
    """
    Return (citation_page, used_label).

    Prefer explicit PDF page labels. Sutton & Barto's second edition has no
    embedded labels; its printed page 1 is PDF index 14 (zero-based).
    Front matter has Roman-numbered pages, so retain the physical PDF page
    number there rather than inventing a printed Arabic page number.
    """
    try:
        label = page.get_label()
        if label:
            label = label.strip()
            if label.isdigit():
                return int(label), True
    except Exception:
        pass

    if book_slug == "SuttonBartoIPRLBook2ndEd" and pdf_idx >= 14:
        return pdf_idx - 13, False

    return pdf_idx + 1, False


def parse_figure_page_idx(filename: str, fig_ext: str = "png", max_pages: Optional[int] = None) -> Optional[int]:
    """
    Extract and validate zero-based page index from pymupdf4llm figure filename.
    PyMuPDF4LLM generates filenames with 1-based page numbers:
      '{stem}-{page_1based:04d}-{img_idx:02d}.{ext}' (e.g. '...pdf-0056-02.png').

    Validation rules:
      1. Correctly parses filename page number via regex.
      2. Converts 1-based page number to 0-based page index.
      3. Rejects invalid or negative indexes (raw_page <= 0, or pg_idx >= max_pages).
      4. Logs a warning when a filename cannot be parsed.
      5. Returns None when invalid (caller rejects figure rather than silently assigning None).

    Returns:
        int: 0-based page index (e.g. 55 for page 56).
        None: if the filename cannot be parsed or produces an invalid/negative index.
    """
    ext = fig_ext.lstrip(".")
    m = re.search(
        r"-(\d+)-\d+\." + re.escape(ext) + r"$",
        filename,
    )
    if not m:
        print(f"    [warning] Could not parse page number from figure filename: '{filename}'")
        return None

    try:
        raw_page = int(m.group(1))
        pg_idx = raw_page - 1
        if pg_idx < 0:
            print(f"    [warning] Rejected invalid negative page index ({pg_idx}) from figure filename: '{filename}' (raw page: {raw_page})")
            return None
        if max_pages is not None and pg_idx >= max_pages:
            print(f"    [warning] Rejected out-of-range page index ({pg_idx} >= {max_pages}) from figure filename: '{filename}'")
            return None
        return pg_idx
    except (ValueError, TypeError) as e:
        print(f"    [warning] Failed to convert page number in figure filename '{filename}': {e}")
        return None
