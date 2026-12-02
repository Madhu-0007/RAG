"""
math_repair.py — Hybrid deterministic TeX PDF span repair + targeted vision OCR.

Repairs the two main failure modes in textbook PDF extraction:
1. Type1 TeX fonts (`CMEX10`, `CMSY*`, `MSBM10`, `EUSM10`) whose glyph codes collide
   with ASCII/control bytes or emit `\\ufffd`, plus 2D vertical layout scrambling of
   fractions, `\\sum`/`\\prod` limits, wide tildes, and sub/superscripts.
2. Subset TrueType `Symbol` fonts (`!`, `"`, `#`, ...) in embedded Illustrator diagrams
   and noisy bitmap/plot OCR blocks inside `<!-- Start of picture text -->` blocks,
   repaired via cached local vision OCR (`gemma3:4b`) with draft label anchoring.
"""

from __future__ import annotations

import base64
import hashlib
import json
import re
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import unicodedata

import pymupdf

# Adobe/TeX PostScript glyph name -> clean Unicode math character
GLYPH_TO_UNICODE: Dict[str, str] = {
    "summationdisplay": "∑",
    "summationtext": "∑",
    "productdisplay": "∏",
    "producttext": "∏",
    "integraldisplay": "∫",
    "integraltext": "∫",
    "coproductdisplay": "∐",
    "coproducttext": "∐",
    "uniondisplay": "⋃",
    "uniontext": "⋃",
    "intersectiondisplay": "⋂",
    "intersectiontext": "⋂",
    "parenleftbig": "(",
    "parenleftBig": "(",
    "parenleftbigg": "(",
    "parenleftBigg": "(",
    "parenrightbig": ")",
    "parenrightBig": ")",
    "parenrightbigg": ")",
    "parenrightBigg": ")",
    "bracketleftbig": "[",
    "bracketleftBig": "[",
    "bracketleftbigg": "[",
    "bracketleftBigg": "[",
    "bracketlefttp": "[",
    "bracketleftbt": "[",
    "bracketrightbig": "]",
    "bracketrightBig": "]",
    "bracketrightbigg": "]",
    "bracketrightBigg": "]",
    "bracketrighttp": "]",
    "bracketrightbt": "]",
    "braceleftbig": "{",
    "braceleftBig": "{",
    "braceleftbigg": "{",
    "braceleftBigg": "{",
    "bracelefttp": "{",
    "braceleftmid": "{",
    "braceleftbt": "{",
    "bracerightbig": "}",
    "bracerightBig": "}",
    "bracerightbigg": "}",
    "bracerightBigg": "}",
    "bracerighttp": "}",
    "bracerightmid": "}",
    "bracerightbt": "}",
    "angbracketleftbig": "⟨",
    "angbracketleftBig": "⟨",
    "angbracketleftbigg": "⟨",
    "angbracketleftBigg": "⟨",
    "angbracketrightbig": "⟩",
    "angbracketrightBig": "⟩",
    "angbracketrightbigg": "⟩",
    "angbracketrightBigg": "⟩",
    "floorleftbig": "⌊",
    "floorleftBig": "⌊",
    "floorrightbig": "⌋",
    "floorrightBig": "⌋",
    "ceilingleftbig": "⌈",
    "ceilingleftBig": "⌈",
    "ceilingrightbig": "⌉",
    "ceilingrightBig": "⌉",
    "vextendsingle": "|",
    "vextenddouble": "‖",
    "bar": "|",
    "bardbl": "‖",
    "radicalbig": "√",
    "radicalBig": "√",
    "radicalbigg": "√",
    "radicalBigg": "√",
    "radical": "√",
    "tildewide": "~",
    "tildewider": "~",
    "tildewidest": "~",
    "hatwide": "^",
    "hatwider": "^",
    "hatwidest": "^",
    "minus": "−",
    "periodcentered": "·",
    "multiply": "×",
    "asteriskmath": "*",
    "divide": "÷",
    "plusminus": "±",
    "minusplus": "∓",
    "circleplus": "⊕",
    "circlemultiply": "⊗",
    "bullet": "•",
    "lessequal": "≤",
    "greaterequal": "≥",
    "approxequal": "≈",
    "equivalence": "≡",
    "proportional": "∝",
    "lessmuch": "≪",
    "greatermuch": "≫",
    "arrowleft": "←",
    "arrowright": "→",
    "arrowup": "↑",
    "arrowdown": "↓",
    "arrowdblleft": "⇐",
    "arrowdblright": "⇒",
    "arrowboth": "↔",
    "mapstochar": "↦",
    "prime": "′",
    "infinity": "∞",
    "element": "∈",
    "notelement": "∉",
    "owner": "∋",
    "propersubset": "⊂",
    "propersuperset": "⊃",
    "reflexsubset": "⊆",
    "reflexsuperset": "⊇",
    "intersection": "∩",
    "union": "∪",
    "logicaland": "∧",
    "logicalor": "∨",
    "logicalnot": "¬",
    "universal": "∀",
    "existential": "∃",
    "emptyset": "∅",
    "nabla": "∇",
    "partialdiff": "∂",
    "latticetop": "⊤",
    "perpendicular": "⊥",
    "angle": "∠",
    "triangle": "△",
    "backslash": "\\",
    "similar": "~",
    "similarequal": "≃",
    "congruent": "≅",
    "negationslash": "/",
    "follow": "≻",
    "precede": "≺",
}

CMEX10_STANDARD: Dict[int, str] = {
    0: "parenleftbig", 1: "parenrightbig", 2: "bracketleftbig", 3: "bracketrightbig",
    4: "floorleftbig", 5: "floorrightbig", 6: "ceilingleftbig", 7: "ceilingrightbig",
    8: "braceleftbig", 9: "bracerightbig", 10: "angbracketleftbig", 11: "angbracketrightbig",
    12: "vextendsingle", 13: "vextenddouble", 14: "slashbig", 15: "backslashbig",
    16: "parenleftBig", 17: "parenrightBig", 18: "parenleftbigg", 19: "parenrightbigg",
    20: "bracketleftbigg", 21: "bracketrightbigg", 22: "bracketleftBigg", 23: "bracketrightBigg",
    24: "floorleftbigg", 25: "floorrightbigg", 26: "braceleftbigg", 27: "bracerightbigg",
    28: "braceleftBigg", 29: "bracerightBigg", 32: "parenleftBigg", 33: "parenrightBigg",
    34: "bracketleftBigg", 35: "bracketrightBigg", 36: "floorleftBigg", 37: "floorrightBigg",
    38: "ceilingleftBigg", 39: "ceilingrightBigg", 40: "braceleftBigg", 41: "bracerightBigg",
    48: "bracketlefttp", 49: "bracketrighttp", 50: "bracketlefttp", 51: "bracketrighttp",
    52: "bracketleftbt", 53: "bracketrightbt", 56: "bracelefttp", 57: "bracerighttp",
    58: "braceleftbt", 59: "bracerightbt", 60: "braceleftmid", 61: "bracerightmid",
    62: "braceleftbt", 63: "bracerightbt", 80: "summationtext", 81: "producttext",
    82: "integraltext", 88: "summationdisplay", 89: "productdisplay", 90: "integraldisplay",
    98: "hatwide", 99: "hatwider", 100: "hatwidest",
    101: "tildewide", 102: "tildewider", 103: "tildewidest",
    104: "bracketleftBig", 105: "bracketrightBig",
    112: "radicalbig", 113: "radicalBig", 114: "radicalbigg", 115: "radicalBigg",
}

CMSY_SPECIAL: Dict[int, str] = {
    0: "−", 1: "·", 2: "×", 3: "*", 4: "÷", 15: "•",
    17: "≡", 18: "⊆", 19: "⊇", 20: "≤", 21: "≥",
    24: "∼", 25: "≈", 26: "⊂", 27: "⊃",
    28: "≪", 29: "≫", 32: "←", 33: "→", 34: "↑", 35: "↓",
    36: "↔", 40: "⇐", 41: "⇒", 48: "′", 49: "∞", 50: "∈", 51: "∋",
    54: "/", 55: "↦", 56: "∀", 57: "∃", 58: "¬", 59: "∅",
    62: "⊤", 63: "⊥", 102: "{", 103: "}", 106: "|", 110: "\\", 112: "√", 114: "∇",
}

MSBM_SPECIAL: Dict[str, str] = {"E": "𝔼", "R": "ℝ", "N": "ℕ", "Z": "ℤ", "P": "ℙ", "Q": "ℚ"}

# Vertical piece extension glyphs (duplicate visual bars across multi-line brackets/braces)
VERTICAL_PART_CODES = {48, 49, 50, 51, 52, 53, 56, 57, 58, 59, 60, 61, 62, 63, 12, 13}


def parse_font_encoding_map(doc: Optional[pymupdf.Document], page: Any) -> Dict[str, Dict[int, str]]:
    """Build font-basename -> {byte_code: unicode} lookup from PDF Encoding/PFB streams."""
    out: Dict[str, Dict[int, str]] = {}
    if doc is None or not hasattr(page, "get_fonts"):
        return out
    try:
        fonts = page.get_fonts()
    except Exception:
        return out

    for f in fonts:
        xref, _, ftype, basefont, _, _ = f
        if ftype != "Type1":
            continue
        short = basefont.split("+")[-1]
        code_map = out.setdefault(short, {})

        try:
            fd_val = doc.xref_get_key(xref, "FontDescriptor")
            if fd_val[0] == "xref":
                ff_val = doc.xref_get_key(int(fd_val[1].split()[0]), "FontFile")
                if ff_val[0] == "xref":
                    raw = doc.xref_stream(int(ff_val[1].split()[0]))[:4096].decode("latin1", errors="replace")
                    for m in re.finditer(r"\bdup\s+(\d+)\s+/([A-Za-z0-9_.-]+)\s+put", raw):
                        gname = m.group(2)
                        if gname in GLYPH_TO_UNICODE:
                            code_map.setdefault(int(m.group(1)), GLYPH_TO_UNICODE[gname])
        except Exception:
            pass

        try:
            enc_val = doc.xref_get_key(xref, "Encoding")
            if enc_val[0] == "xref":
                enc_obj = doc.xref_object(int(enc_val[1].split()[0]))
                m_diff = re.search(r"/Differences\s*\[(.*?)\]", enc_obj, re.S)
                if m_diff:
                    cur_code = 0
                    for tok in re.findall(r"\d+|/[A-Za-z0-9_.-]+", m_diff.group(1)):
                        if tok.startswith("/"):
                            gname = tok[1:]
                            if gname in GLYPH_TO_UNICODE:
                                code_map[cur_code] = GLYPH_TO_UNICODE[gname]
                            cur_code += 1
                        else:
                            cur_code = int(tok)
        except Exception:
            pass

        if short.startswith("CMEX"):
            for code, gname in CMEX10_STANDARD.items():
                if gname in GLYPH_TO_UNICODE:
                    code_map.setdefault(code, GLYPH_TO_UNICODE[gname])
        elif short.startswith("CMSY"):
            for code, sym in CMSY_SPECIAL.items():
                code_map.setdefault(code, sym)
    return out


def decode_tex_span(span_text: str, font_name: str, font_tables: Dict[str, Dict[int, str]]) -> str:
    """Decode TeX Type1 span characters deterministically using encoding tables."""
    short = font_name.split("+")[-1]
    if short.startswith("MSBM"):
        return "".join(MSBM_SPECIAL.get(ch, ch) for ch in span_text)

    if short.startswith("CMSY") and "7→" in span_text:
        span_text = span_text.replace("7→", "↦")

    is_cmex = short.startswith("CMEX")
    is_cmsy = short.startswith("CMSY")
    table = font_tables.get(short, {})
    if not (is_cmex or is_cmsy or any(ord(c) < 32 or c == "\ufffd" for c in span_text)):
        return span_text

    out: List[str] = []
    for ch in span_text:
        o = ord(ch)
        if is_cmex:
            if o in table:
                out.append(table[o])
            elif ch in ("\ufffd", "\x00"):
                out.append("")
            elif o in CMEX10_STANDARD and CMEX10_STANDARD[o] in GLYPH_TO_UNICODE:
                out.append(GLYPH_TO_UNICODE[CMEX10_STANDARD[o]])
            else:
                out.append(ch)
        elif is_cmsy and (o < 32 or ch == "\ufffd"):
            out.append(table.get(o, ch))
        else:
            out.append(table.get(o, ch) if (o < 32 or ch == "\ufffd") else ch)
    return "".join(out)


def _join_tokens_2d(
    tokens: List[Dict[str, Any]],
    base_oy: Optional[float] = None,
    base_sz: float = 12.0,
) -> str:
    """Serialize positioned spans into linear math text using true character origin baselines."""
    if not tokens:
        return ""

    # Sort left-to-right, and at equal x put subscripts (higher origin_y) slightly before superscripts
    # when ordering sub/sup pairs like G_t^{t+n}, except keep normal reading order
    tokens = sorted(tokens, key=lambda s: (round(s["bbox"][0], 1), -s["oy"]))

    if base_oy is None:
        normal = [t["oy"] for t in tokens if t["size"] >= 9.5 and not t.get("is_big_op")]
        all_oy = normal if normal else [t["oy"] for t in tokens]
        base_oy = sorted(all_oy)[len(all_oy) // 2]

    # Attach wide accents (CMEX10 ~, CMR ˆ/¯) onto horizontally aligned base letters
    used = set()
    accents: Dict[int, str] = {}
    comb_map = {"~": "\u0303", "ˆ": "\u0302", "^": "\u0302", "¯": "\u0304"}
    for idx, t in enumerate(tokens):
        txt = t["text"].strip()
        if txt in comb_map and (t["short"].startswith("CMEX") or txt in ("ˆ", "¯")):
            tcx = 0.5 * (t["bbox"][0] + t["bbox"][2])
            best_j, best_d = None, 8.0
            for j, bt in enumerate(tokens):
                if j == idx or j in used:
                    continue
                if bt["text"].strip() in comb_map:
                    continue
                bcx = 0.5 * (bt["bbox"][0] + bt["bbox"][2])
                d = abs(tcx - bcx)
                # Accent must overlap close horizontally and be near same line
                if d < best_d and bt["text"].strip() and abs(bt["oy"] - t["oy"]) <= 12.0:
                    best_d = d
                    best_j = j
            if best_j is not None:
                used.add(idx)
                accents[best_j] = comb_map[txt]

    parts: List[str] = []
    local_base_oy = base_oy
    local_base_x1 = -1e9
    i = 0
    while i < len(tokens):
        if i in used:
            i += 1
            continue
        t = tokens[i]
        txt = t["text"]
        if i in accents and txt.strip():
            s_strip = txt.lstrip()
            lead = txt[: len(txt) - len(s_strip)]
            txt = f"{lead}{s_strip[0]}{accents[i]}{s_strip[1:]}"

        is_small = t["size"] <= 0.85 * base_sz and not t.get("is_frac") and not t.get("is_big_op")
        ref_oy = (
            local_base_oy
            if (is_small and (t["bbox"][0] - local_base_x1) <= 10.0 and abs(local_base_oy - base_oy) <= 9.0)
            else base_oy
        )
        dy = t["oy"] - ref_oy

        if is_small and dy <= -2.2:
            sup_buf = [txt.strip()]
            prev_x1 = t["bbox"][2]
            j = i + 1
            while j < len(tokens):
                if j in used:
                    j += 1
                    continue
                nt = tokens[j]
                ndy = nt["oy"] - ref_oy
                if nt["size"] <= 0.85 * base_sz and not nt.get("is_big_op") and ndy <= -2.0 and (nt["bbox"][0] - prev_x1) < 8.0:
                    sup_buf.append(nt["text"].strip())
                    prev_x1 = nt["bbox"][2]
                    j += 1
                else:
                    break
            s_sup = "".join(sup_buf)
            if set(s_sup) <= {"′", "'"}:
                parts.append(s_sup)
            else:
                parts.append(f"^{{{s_sup}}}" if len(s_sup) > 1 else f"^{s_sup}")
            i = j
            continue

        if is_small and dy >= 1.2:
            sub_buf = [txt.strip()]
            prev_x1 = t["bbox"][2]
            j = i + 1
            while j < len(tokens):
                if j in used:
                    j += 1
                    continue
                nt = tokens[j]
                ndy = nt["oy"] - ref_oy
                if nt["size"] <= 0.85 * base_sz and not nt.get("is_big_op") and ndy >= 1.0 and (nt["bbox"][0] - prev_x1) < 8.0:
                    sub_buf.append(nt["text"].strip())
                    prev_x1 = nt["bbox"][2]
                    j += 1
                else:
                    break
            s_sub = "".join(sub_buf)
            parts.append(f"_{{{s_sub}}}" if len(s_sub) > 1 else f"_{s_sub}")
            i = j
            continue

        if not is_small and not t.get("is_frac") and not t.get("is_cmex_delim"):
            local_base_oy = t["oy"]
            local_base_x1 = t["bbox"][2]
        parts.append(txt)
        i += 1

    out = " ".join(p for p in parts if p)
    out = re.sub(r"\s+([_^])", r"\1", out)
    out = re.sub(r"\s+([,.;:)])", r"\1", out)
    out = re.sub(r"([(])\s+", r"\1", out)
    # Remove spaces inserted inside function calls / variables like `v_π (S_t)` vs keeping binary ops spaced
    out = re.sub(r"\s+([\(\[])(?=[A-Za-z0-9_])", r"\1", out)
    out = re.sub(r"[ \t]+", " ", out).strip()
    return out


def reconstruct_region_2d(
    doc: Optional[pymupdf.Document],
    page: Any,
    rect: pymupdf.Rect,
    font_tables: Optional[Dict[str, Dict[int, str]]] = None,
) -> str:
    """Reconstruct equations/lines inside a PDF bbox with exact baselines, fractions, and ∑/∏ limits."""
    if font_tables is None:
        font_tables = parse_font_encoding_map(doc, page)

    rawdict = page.get_text("rawdict")
    spans: List[Dict[str, Any]] = []
    for b in rawdict.get("blocks", []):
        if b.get("type", 0) != 0:
            continue
        for l in b.get("lines", []):
            for s in l.get("spans", []):
                sb = s["bbox"]
                scy = 0.5 * (sb[1] + sb[3])
                scx = 0.5 * (sb[0] + sb[2])
                if not (rect.y0 <= scy <= rect.y1 and rect.x0 <= scx <= rect.x1):
                    continue
                chars = s.get("chars", [])
                raw = "".join(c.get("c", "") for c in chars)
                short = s["font"].split("+")[-1]
                if not raw.strip() and not short.startswith("CMEX"):
                    continue
                # Skip tall redundant vertical delimiter extensions except mid/single pieces
                if short.startswith("CMEX") and len(raw) == 1 and ord(raw) in VERTICAL_PART_CODES:
                    continue
                if short.startswith("CMEX") and raw and all(ord(ch) in VERTICAL_PART_CODES for ch in raw):
                    continue
                dec = decode_tex_span(raw, s["font"], font_tables)
                if not dec.strip():
                    continue
                oy = chars[0]["origin"][1] if chars else (0.5 * (s["bbox"][1] + s["bbox"][3]))
                is_big_op = short.startswith("CMEX") and any(c in dec for c in ("∑", "∏", "∫"))
                raw_strip = raw.strip()
                is_text_big_op = is_big_op and (
                    (len(raw_strip) == 1 and ord(raw_strip) in (80, 81, 82))
                    or (raw_strip in ("P", "Q", "R"))
                )
                is_cmex_delim = short.startswith("CMEX") and dec.strip() in ("(", ")", "[", "]", "{", "}", "|", "⟨", "⟩", "‖")
                eff_oy = float(oy) + 11.0 if is_cmex_delim else float(oy)
                spans.append({
                    "text": dec,
                    "bbox": tuple(s["bbox"]),
                    "oy": eff_oy,
                    "raw_oy": float(oy),
                    "size": float(s["size"]),
                    "short": short,
                    "is_big_op": is_big_op,
                    "is_text_big_op": is_text_big_op,
                    "is_cmex_delim": is_cmex_delim,
                    "consumed": False,
                })

    if not spans:
        return ""

    # 1. Attach upper/lower limits to ∑ / ∏ / ∫ BEFORE fraction detection so limits/ops stay inside numerators!
    def _attached_to_upper_token(cand: Dict[str, Any], op_raw_oy: float) -> bool:
        cx0 = cand["bbox"][0]
        coy = cand["oy"]
        for nt in spans:
            if nt is cand or nt["consumed"] or nt["is_big_op"] or nt.get("is_cmex_delim"):
                continue
            if nt["size"] >= 9.5 and nt["oy"] < op_raw_oy - 4.0 and abs(nt["oy"] - coy) <= 5.5:
                if -0.5 <= cx0 - nt["bbox"][2] <= 3.0:
                    return True
        return False

    for sp in spans:
        if sp["consumed"] or not sp["is_big_op"]:
            continue
        sx0, sy0, sx1, sy1 = sp["bbox"]
        op_oy = sp["raw_oy"]
        up_sp: List[Dict[str, Any]] = []
        lo_sp: List[Dict[str, Any]] = []

        if sp.get("is_text_big_op"):
            eff_oy = op_oy + 9.0
            # Find leftmost normal token/delimiter to the right on the same math baseline
            stop_x = sx1 + 60.0
            for nt in spans:
                if nt is sp or nt["consumed"] or nt["bbox"][0] < sx1 - 1.5:
                    continue
                if nt.get("is_cmex_delim") and (nt["bbox"][1] <= eff_oy <= nt["bbox"][3]):
                    stop_x = min(stop_x, nt["bbox"][0])
                elif (nt["size"] >= 9.5 or nt["is_big_op"]) and abs(nt["oy"] - eff_oy) <= 6.5:
                    stop_x = min(stop_x, nt["bbox"][0])

            for c in spans:
                if c is sp or c["consumed"] or c["is_big_op"] or c.get("is_cmex_delim"):
                    continue
                if c["size"] <= 9.5 and sx1 - 1.5 <= c["bbox"][0] < stop_x - 0.5:
                    if op_oy - 2.0 <= c["oy"] <= op_oy + 16.0:
                        if c["oy"] < eff_oy - 2.0:
                            up_sp.append(c)
                        else:
                            lo_sp.append(c)
        else:
            eff_oy = op_oy + 11.4
            for c in spans:
                if c is sp or c["consumed"] or c["is_big_op"] or c.get("is_cmex_delim"):
                    continue
                ccx = 0.5 * (c["bbox"][0] + c["bbox"][2])
                if c["size"] <= 9.5 and sx0 - 6.0 <= ccx <= sx1 + 6.0:
                    if _attached_to_upper_token(c, op_oy):
                        continue
                    if op_oy - 5.5 <= c["oy"] <= op_oy + 2.0:
                        up_sp.append(c)
                    elif op_oy + 19.0 <= c["oy"] <= op_oy + 30.0:
                        lo_sp.append(c)

        if up_sp or lo_sp:
            for c in up_sp + lo_sp:
                c["consumed"] = True
            lo_txt = _join_tokens_2d(sorted(lo_sp, key=lambda s: s["bbox"][0]))
            up_txt = _join_tokens_2d(sorted(up_sp, key=lambda s: s["bbox"][0]))
            sym = sp["text"].strip()
            if lo_txt:
                sym += f"_{{{lo_txt}}}"
            if up_txt:
                sym += f"^{{{up_txt}}}"
            sp["text"] = sym
        sp["oy"] = eff_oy
        sp["raw_oy"] = eff_oy
        if sp.get("is_text_big_op"):
            sp["bbox"] = (sx0, eff_oy - 8.0, sx1, eff_oy + 6.0)

    # 2. Detect horizontal fraction bars inside rect (expand thin 0-height rects before intersects!)
    hbars: List[Tuple[float, float, float]] = []
    for dr in page.get_drawings():
        r = dr.get("rect")
        if not r:
            continue
        # Zero-height lines report r.is_empty == True in PyMuPDF unless padded slightly
        padded_r = pymupdf.Rect(r.x0 - 0.5, r.y0 - 0.5, r.x1 + 0.5, r.y1 + 0.5)
        if not padded_r.intersects(rect):
            continue
        if abs(r.y1 - r.y0) <= 2.6 and 4.0 <= (r.x1 - r.x0) <= 400.0:
            hbars.append((0.5 * (r.y0 + r.y1), r.x0, r.x1))

    synth_fracs: List[Dict[str, Any]] = []
    for by, bx0, bx1 in sorted(hbars, key=lambda z: (z[2] - z[1])):  # narrowest bars first
        def _cx(sp: Dict[str, Any]) -> float:
            return 0.5 * (sp["bbox"][0] + sp["bbox"][2])

        num_sp = [
            sp for sp in spans
            if not sp["consumed"]
            and bx0 - 1.5 <= _cx(sp) <= bx1 + 1.5
            and (not sp.get("is_cmex_delim") or (bx0 + 0.5 <= _cx(sp) <= bx1 - 0.5))
            and by - 18.5 <= sp["oy"] <= by - 1.5
        ]
        den_sp = [
            sp for sp in spans
            if not sp["consumed"]
            and bx0 - 1.5 <= _cx(sp) <= bx1 + 1.5
            and (not sp.get("is_cmex_delim") or (bx0 + 0.5 <= _cx(sp) <= bx1 - 0.5))
            and by + 2.5 <= sp["oy"] <= by + 19.0
        ]
        if num_sp and den_sp:
            for sp in num_sp + den_sp:
                sp["consumed"] = True
            num_txt = _join_tokens_2d(num_sp)
            den_txt = _join_tokens_2d(den_sp)
            n_fmt = f"({num_txt})" if any(op in num_txt for op in [" ", "+", "−", "-", ","]) else num_txt
            d_fmt = f"({den_txt})" if any(op in den_txt for op in [" ", "+", "−", "-", ","]) else den_txt
            synth_fracs.append({
                "text": f"{n_fmt}/{d_fmt}",
                "bbox": (bx0, by - 6.0, bx1, by + 6.0),
                "oy": by + 3.0,
                "size": 12.0,
                "short": "FRAC",
                "is_big_op": False,
                "is_cmex_delim": False,
                "is_frac": True,
                "consumed": False,
            })

    spans.extend(synth_fracs)

    active = [sp for sp in spans if not sp["consumed"]]
    if not active:
        return ""

    # 3. Cluster remaining tokens into separate horizontal equation rows by origin_y
    # Big CMEX delimiters never start a separate phantom row!
    anchors = [sp for sp in active if sp["size"] >= 9.5 and not sp.get("is_frac") and not sp.get("is_cmex_delim")]
    if not anchors:
        anchors = [sp for sp in active if not sp.get("is_cmex_delim")] or active
    anchors.sort(key=lambda sp: sp["oy"])
    row_oys: List[float] = []
    for a in anchors:
        if not row_oys or abs(a["oy"] - row_oys[-1]) > 4.8:
            row_oys.append(a["oy"])
        else:
            row_oys[-1] = 0.5 * (row_oys[-1] + a["oy"])

    rows: List[List[Dict[str, Any]]] = [[] for _ in row_oys]
    for sp in active:
        if sp.get("is_cmex_delim"):
            # Map tall delimiter bbox to the row inside/closest to its vertical center (excluding phantom scripts)
            ym = 0.5 * (sp["bbox"][1] + sp["bbox"][3])
            best_r = min(range(len(row_oys)), key=lambda r_idx: abs(ym - row_oys[r_idx]))
            sp["oy"] = row_oys[best_r]
        else:
            best_r = min(range(len(row_oys)), key=lambda r_idx: abs(sp["oy"] - row_oys[r_idx]))
        rows[best_r].append(sp)

    lines = [_join_tokens_2d(r, base_oy=row_oys[idx]) for idx, r in enumerate(rows) if r]
    return "\n".join(ln for ln in lines if ln)


def clean_vision_output(raw: str) -> str:
    """Normalize gemma3:4b HTML/LaTeX markdown quirks into crisp plain Unicode/math notation."""
    t = raw.strip()
    # Strip fenced markdown blocks if any
    t = re.sub(r"^```[a-zA-Z]*\s*|\s*```$", "", t, flags=re.S).strip()
    t = re.sub(r"<sub>(.*?)</sub>", r"_{\1}", t, flags=re.I)
    t = re.sub(r"<sup>(.*?)</sup>", r"^{\1}", t, flags=re.I)
    t = re.sub(r"\$\$(.*?)\$\$", r"\1", t, flags=re.S)
    # Remove single inline $ wrappers cleanly
    t = re.sub(r"(?<!\\)\$([^$\n]+)\$", r"\1", t)
    # Convert common LaTeX tokens to clean readable Unicode
    repls = {
        r"\alpha": "α", r"\beta": "β", r"\gamma": "γ", r"\delta": "δ", r"\epsilon": "ε",
        r"\varepsilon": "ε", r"\lambda": "λ", r"\pi": "π", r"\mu": "μ", r"\rho": "ρ",
        r"\sigma": "σ", r"\theta": "θ", r"\nabla": "∇", r"\partial": "∂",
        r"\leftarrow": "←", r"\rightarrow": "→", r"\infty": "∞", r"\le": "≤",
        r"\leq": "≤", r"\ge": "≥", r"\geq": "≥", r"\approx": "≈", r"\neq": "≠",
        r"\in": "∈", r"\forall": "∀", r"\cdot": "·", r"\times": "×", r"\sum": "∑",
        r"\prod": "∏", r"\mathbb{E}": "𝔼", r"\mathbb{R}": "ℝ", r"\mathbb{I}": "𝕀",
        r"\left": "", r"\right": "", r"\star": "∗",
    }
    for k, v in repls.items():
        t = t.replace(k, v)
    t = re.sub(r"\\text\{([^}]*)\}", r"\1", t)
    t = re.sub(r"\n{3,}", "\n\n", t)
    return t.strip()


def load_vision_cache(cache_path: Path) -> Dict[str, str]:
    if cache_path.exists():
        try:
            with open(cache_path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
    return {}


def save_vision_cache(cache: Dict[str, str], cache_path: Path) -> None:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with open(cache_path, "w", encoding="utf-8") as f:
        json.dump(cache, f, ensure_ascii=False, indent=2)


def call_gemma3_vision_bytes(
    img_bytes: bytes,
    prompt: str,
    cache: Dict[str, str],
    cache_path: Optional[Path] = None,
    host: str = "http://127.0.0.1:11434",
    model: str = "gemma3:4b",
) -> str:
    """Transcribe a formula/diagram PNG using Ollama vision with persistent disk caching."""
    h_key = hashlib.sha256(img_bytes + prompt[:120].encode("utf-8", errors="ignore")).hexdigest()[:24]
    if h_key in cache:
        return cache[h_key]

    b64 = base64.b64encode(img_bytes).decode("ascii")
    payload = {
        "model": model,
        "prompt": prompt,
        "images": [b64],
        "stream": False,
        "keep_alive": "10m",
        "options": {"temperature": 0.0, "num_ctx": 2048, "num_predict": 320},
    }
    req = urllib.request.Request(
        f"{host.rstrip('/')}/api/generate",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=90) as resp:
        res = json.loads(resp.read().decode("utf-8")).get("response", "").strip()
    cleaned = clean_vision_output(res)
    cache[h_key] = cleaned
    if cache_path is not None:
        save_vision_cache(cache, cache_path)
    return cleaned


def _rect_between_prose(
    page: pymupdf.Page,
    prev_hint: str,
    next_hint: str,
    pic_body: str,
    min_scan_y: float = 0.0,
) -> Tuple[pymupdf.Rect, bool, bool]:
    """Tightly localize a picture-text block sequentially using prev/next prose lines and block anchors.

    Returns ``(rect, has_sym_ttf, is_tight)``. ``is_tight`` is True only when both upper and lower
    boundaries were reliably anchored and the region height is plausible for an equation/figure.
    """
    # (y0, y1, txt, has_sym, is_prose, is_conn, x0, has_cmex)
    lines_info: List[Tuple[float, float, str, bool, bool, bool, float, bool]] = []
    for b in page.get_text("dict").get("blocks", []):
        if b.get("type", 0) != 0:
            continue
        for l in b.get("lines", []):
            spans = l.get("spans", [])
            txt = "".join(s["text"] for s in spans).strip()
            if not txt:
                continue
            nfkc_txt = unicodedata.normalize("NFKC", txt)
            has_sym = any(
                "symbol" in s["font"].lower() and any(ch in s["text"] for ch in "!\"#$%&")
                for s in spans
            )
            has_cmex = any("cmex" in s["font"].lower() for s in spans)
            has_eq_sign = "=" in nfkc_txt or "≤" in nfkc_txt or "≥" in nfkc_txt
            maj_text_font = sum(
                1 for s in spans
                if "cmr" in s["font"].lower() or "cmsl" in s["font"].lower() or "cmti" in s["font"].lower()
            ) >= max(1, len(spans) // 2)
            alpha_words = re.findall(r"[A-Za-z]{3,}", nfkc_txt)
            is_header = l["bbox"][3] <= 95.0 and (
                "CHAPTER" in nfkc_txt or bool(re.match(r"^\d+\.\d+\.\s+[A-Z ]{4,}", nfkc_txt))
            )
            is_prose = bool(
                is_header
                or (
                    l["bbox"][0] <= 125.0
                    and (l["bbox"][2] - l["bbox"][0]) >= 220.0
                    and maj_text_font
                    and not has_cmex
                )
                or (
                    l["bbox"][0] <= 130.0
                    and len(alpha_words) >= 3
                    and maj_text_font
                    and not has_eq_sign
                    and not has_cmex
                )
            )
            is_conn = bool(
                not is_prose
                and l["bbox"][0] <= 125.0
                and maj_text_font
                and not has_cmex
                and not has_eq_sign
                and re.match(r"^(where|and|or|with|for|or,)\b", nfkc_txt.strip().lower())
            )
            lines_info.append((l["bbox"][1], l["bbox"][3], txt, has_sym, is_prose, is_conn, l["bbox"][0], has_cmex))
    lines_info.sort(key=lambda x: x[0])

    def _clean_anchor(s: str) -> List[str]:
        s = unicodedata.normalize("NFKC", s)
        s = re.sub(r"[*_`#<>]|<!--.*?-->", " ", s)
        return [w.lower() for w in re.findall(r"[A-Za-z0-9]{3,}", s)]

    prev_words = _clean_anchor(prev_hint)[-8:]
    next_words = _clean_anchor(next_hint)[:8]

    y_top = min_scan_y
    y_bot = float(page.rect.height)
    found_top = False
    found_bot = False
    eq_found = False

    # Check if this block has explicit equation number(s) `(X.Y)` — handle single or aligned multi-row eqs!
    eq_nums = re.findall(r"\((\d+\.\d+)\)", pic_body)
    if eq_nums:
        eq_toks = [f"({n})" for n in eq_nums]
        eq_positions: List[Tuple[float, float]] = []
        for eq_tok in eq_toks:
            candidates = [
                (ly0, ly1, lx0, l_prose)
                for ly0, ly1, ltxt, _, l_prose, _, lx0, _ in lines_info
                if eq_tok in ltxt and (lx0 >= 410.0 or ltxt.strip().endswith(eq_tok) or not l_prose)
            ]
            chosen = next((c for c in candidates if c[0] >= min_scan_y - 8.0), candidates[0] if candidates else None)
            if chosen is not None:
                eq_positions.append((chosen[0], chosen[1]))

        if eq_positions:
            eq_ly0 = min(p[0] for p in eq_positions)
            eq_ly1 = max(p[1] for p in eq_positions)
            eq_found = True
            up_b = 0.0
            dn_b = float(page.rect.height)
            # Find nearest prose/connector boundaries above the first eq and below the last eq
            for py0, py1, ptxt, _, p_prose, p_conn, _, _ in lines_info:
                if (p_prose or p_conn) and py1 <= eq_ly0 - 2.0:
                    up_b = max(up_b, py1 + 0.5)
                elif (p_prose or p_conn) and py0 >= eq_ly1 + 2.0:
                    dn_b = min(dn_b, py0 - 0.5)
                    break
            # Also split stacked adjacent equations whose own `(X.Y)` labels lie outside this block
            eq_tok_set = set(eq_toks)
            other_eq_ys = [
                (ly0, ly1)
                for ly0, ly1, ltxt, _, l_prose, _, lx0, _ in lines_info
                if lx0 >= 420.0
                and (m_lbl := re.search(r"\(\d+\.\d+\)", ltxt))
                and m_lbl.group(0) not in eq_tok_set
            ]
            for oy0, oy1 in other_eq_ys:
                if up_b <= oy1 <= eq_ly0 - 8.0:
                    mid_lines = [l for l in lines_info if oy0 <= l[0] and l[1] <= eq_ly1]
                    max_gap, split_y = 0.0, oy1 + 4.0
                    for a_l, b_l in zip(mid_lines, mid_lines[1:]):
                        gap = b_l[0] - a_l[1]
                        if gap > max_gap and a_l[1] >= oy1 - 2.0 and b_l[0] <= eq_ly0 + 4.0:
                            max_gap = gap
                            split_y = 0.5 * (a_l[1] + b_l[0])
                    up_b = max(up_b, split_y if max_gap >= 6.0 else oy1 + 6.0)
                elif eq_ly1 + 8.0 <= oy0 <= dn_b:
                    mid_lines = [l for l in lines_info if eq_ly0 <= l[0] and l[1] <= oy1]
                    max_gap, split_y = 0.0, oy0 - 8.0
                    for a_l, b_l in zip(mid_lines, mid_lines[1:]):
                        gap = b_l[0] - a_l[1]
                        if gap > max_gap and a_l[1] >= eq_ly1 - 2.0 and b_l[0] <= oy0 + 4.0:
                            max_gap = gap
                            split_y = 0.5 * (a_l[1] + b_l[0])
                    dn_b = min(dn_b, split_y if max_gap >= 6.0 else oy0 - 12.0)

            y_top = max(up_b, eq_ly0 - 40.0)
            y_bot = min(dn_b, eq_ly1 + 28.0)
            found_top = True
            found_bot = True

    if not eq_found:
        # Sequential prose search: locate prev prose line at or after min_scan_y - 5.0
        if len(prev_words) >= 2:
            best_y1, best_score = None, (0, -1.0)
            for ly0, ly1, ltxt, _, l_prose, l_conn, _, _ in lines_info:
                if ly1 < min_scan_y - 5.0:
                    continue
                lwords = _clean_anchor(ltxt)
                hits = sum(1 for w in prev_words if w in lwords)
                # Prefer prose lines matching ending words
                if hits >= min(2, len(prev_words)) and (hits, ly1) > best_score:
                    best_score = (hits, ly1)
                    best_y1 = ly1
            if best_y1 is not None:
                y_top = max(min_scan_y, best_y1 + 0.5)
                found_top = True

        # Locate next prose line strictly AFTER block content
        if len(next_words) >= 2:
            for ly0, ly1, ltxt, _, is_prose, _, _, _ in lines_info:
                if ly0 <= y_top + 6.0:
                    continue
                lwords = _clean_anchor(ltxt)
                hits = sum(1 for w in next_words if w in lwords)
                if hits >= min(3, len(next_words)) or (hits >= 2 and is_prose):
                    y_bot = max(y_top + 8.0, ly0 - 0.5)
                    found_bot = True
                    break

        # Refine using non-prose/connector boundaries & tokens from pic_body
        pic_toks = _clean_anchor(pic_body)
        pic_hits = [
            (ly0, ly1)
            for ly0, ly1, ltxt, _, p_prose, _, _, _ in lines_info
            if ly0 >= max(min_scan_y - 4.0, y_top - 4.0)
            and ly1 <= y_bot + 4.0
            and not p_prose
            and pic_toks
            and any(w in unicodedata.normalize("NFKC", ltxt).lower() for w in pic_toks[:8])
        ]
        if pic_hits and ((y_bot - y_top > 120.0) or not found_top or not found_bot):
            hit_y0, hit_y1 = pic_hits[0][0], pic_hits[-1][1]
            up_b = y_top if found_top else 0.0
            dn_b = y_bot if found_bot else float(page.rect.height)
            for py0, py1, _, _, p_prose, p_conn, _, _ in lines_info:
                if (p_prose or p_conn) and py1 <= hit_y0 - 1.0:
                    up_b = max(up_b, py1 + 0.5)
                elif (p_prose or p_conn) and py0 >= hit_y1 + 1.0:
                    dn_b = min(dn_b, py0 - 0.5)
                    break
            y_top = max(up_b, hit_y0 - 20.0)
            y_bot = min(dn_b, hit_y1 + 20.0)
            found_top = True
            found_bot = True

    is_tight = (
        0.0 <= y_top < y_bot <= float(page.rect.height)
        and 4.0 < (y_bot - y_top) <= 180.0
        and found_top
        and found_bot
    )
    if y_bot <= y_top + 4.0:
        rect = page.rect
        is_tight = False
    else:
        rect = pymupdf.Rect(0.0, y_top, float(page.rect.width), y_bot)

    has_sym_ttf = any(
        hs and ly1 >= rect.y0 and ly0 <= rect.y1
        for ly0, ly1, _, hs, _, _, _, _ in lines_info
    )
    return rect, has_sym_ttf, is_tight


def _needs_vision_block(pic_body: str, has_sym_ttf: bool) -> bool:
    if has_sym_ttf or re.search(r"![\"#$%&'()*+\-\d A-Za-z]|1!\"|TD\(\"|!\s*[,)\d]", pic_body):
        return True
    if re.search(r"\b(Ky a SL|RMS error|Walks / Episodes|epsiode)\b", pic_body):
        return True
    return False


def _should_run_det2d(pic_body: str, has_sym_ttf: bool, page: pymupdf.Page, rect: pymupdf.Rect) -> bool:
    """Return True only for TeX math equation blocks needing 2D/font repair (never plots/diagrams)."""
    if _needs_vision_block(pic_body, has_sym_ttf):
        return False
    if "\ufffd" in pic_body or "7→" in pic_body:
        return True
    # Avoid touching plots, charts, grids, and architectural diagrams that happen to contain `<br>`
    if re.search(
        r"\b(Examples|Average|reward|Optimal|episodes|walks|Walks|terminal state|finish line|starting line|Environment|Agent|greedy|sweep)\b|%",
        pic_body,
    ):
        return False
    has_math_op = any(ch in pic_body for ch in ("=", "≤", "≥", "←", "→", "¯"))
    has_eq_num = bool(re.search(r"\(\d+\.\d+\)", pic_body))
    if not (has_math_op and (has_eq_num or "<br>" in pic_body)):
        return False
    # Check that rect actually contains TeX CMEX/math fraction bar or stacked limit/overline glyphs
    for dr in page.get_drawings():
        r = dr.get("rect")
        if r and abs(r.y1 - r.y0) <= 2.6 and 4.0 <= (r.x1 - r.x0) <= 400.0:
            padded_r = pymupdf.Rect(r.x0 - 0.5, r.y0 - 0.5, r.x1 + 0.5, r.y1 + 0.5)
            if padded_r.intersects(rect):
                return True
    for b in page.get_text("dict").get("blocks", []):
        if b.get("type", 0) != 0:
            continue
        for l in b.get("lines", []):
            lym = 0.5 * (l["bbox"][1] + l["bbox"][3])
            if rect.y0 <= lym <= rect.y1:
                for s in l.get("spans", []):
                    fn = s["font"].split("+")[-1]
                    if fn.startswith("CMEX") or s["text"].strip() in ("max", "argmax", "arg max", "¯"):
                        return True
    return False


def _is_valid_det_repair(det_eq: str, pic_body: str) -> bool:
    """Reject accidental page/prose captures before replacing a picture block."""
    if not det_eq or len(det_eq) > max(480, int(3.5 * len(pic_body))):
        return False
    pic_words = set(re.findall(r"[A-Za-z]{4,}", unicodedata.normalize("NFKC", pic_body).lower()))
    for ln in det_eq.splitlines():
        s = unicodedata.normalize("NFKC", ln.strip())
        if "CHAPTER " in s or re.match(r"^\d+\.\d+\.\s+[A-Z ]{4,}", s):
            return False
        if len(s) >= 55:
            prose_words = [w for w in re.findall(r"\b[a-z]{3,}\b", s)]
            if len(prose_words) >= 7:
                overlap = sum(1 for w in prose_words if w in pic_words)
                if overlap / len(prose_words) < 0.5:
                    return False
    return True


def repair_inline_prose_artifacts(text: str) -> str:
    """Repair known inline TeX/font artifacts left in Markdown prose lines."""
    if not text:
        return text
    # Wide tilde over v or q (`v \ufffd ∗` -> `ṽ∗`)
    text = re.sub(r"([vq])\s*\ufffd\s*∗", r"\1̃∗", text)
    text = re.sub(r"_([vq])_\s*\ufffd\s*([_*∗]+)", r"_\1̃\2", text)
    text = re.sub(r"_([vq])_\s*\ufffd\s*([,\.\)])", r"_\1̃_\2", text)
    # `\mapsto` (`\ufffd→` -> `↦`)
    text = re.sub(r"\ufffd\s*→", "↦", text)
    # Left/right CMEX10 big brackets around Target - OldEstimate
    text = re.sub(r"\ufffd\s*(?=Target\b|_Target\b)", "[", text)
    text = re.sub(r"(?<=OldEstimate)\s*_?\s*\ufffd", "]", text)
    text = text.replace("\ufffd", "")
    return text


def repair_page_markdown(
    doc: Optional[pymupdf.Document],
    pdf_idx: int,
    raw_md: str,
    root_dir: Path,
    vision_cache: Optional[Dict[str, str]] = None,
    cache_path: Optional[Path] = None,
    use_vision: bool = True,
    font_tables: Optional[Dict[str, Dict[int, str]]] = None,
) -> Tuple[str, Dict[str, int]]:
    """Repair all `<!-- Start of picture text -->` math/diagram blocks and inline artifacts on a page."""
    stats = {"det_2d_repairs": 0, "vision_repairs": 0}
    if doc is None or pdf_idx >= doc.page_count:
        return repair_inline_prose_artifacts(raw_md), stats

    page = doc[pdf_idx]
    if font_tables is None:
        font_tables = parse_font_encoding_map(doc, page)
    if vision_cache is None:
        vision_cache = {}

    pattern = re.compile(
        r"(!\[.*?\]\(([^\)]+)\)\s*)"
        r"<!-- Start of picture text -->(.*?)<!-- End of picture text -->",
        re.S,
    )
    pic_strip_re = re.compile(
        r"!\[.*?\]\([^\)]+\)\s*<!-- Start of picture text -->.*?<!-- End of picture text -->",
        re.S,
    )

    cursor_y = [0.0]

    def _repl(m: re.Match) -> str:
        img_md = m.group(1)
        img_rel = m.group(2).strip()
        pic_body = m.group(3).strip()

        s_pos, e_pos = m.start(), m.end()
        prev_prose = pic_strip_re.sub(" ", raw_md[:s_pos])
        next_prose = pic_strip_re.sub(" ", raw_md[e_pos:])
        prev_hint = prev_prose[-220:]
        next_hint = next_prose[:220]
        rect, has_sym_ttf, is_tight = _rect_between_prose(
            page, prev_hint, next_hint, pic_body, min_scan_y=cursor_y[0]
        )
        if is_tight and float(rect.y1) < 0.95 * float(page.rect.height):
            cursor_y[0] = max(cursor_y[0], float(rect.y1) - 4.0)

        if _needs_vision_block(pic_body, has_sym_ttf) and use_vision:
            img_path = Path(img_rel) if Path(img_rel).is_absolute() else (root_dir / img_rel)
            if img_path.exists():
                draft = pic_body.replace("<br>", "\n").strip()
                prompt = (
                    "This textbook diagram/plot has corrupted symbol font characters (such as `!`, `\"`, `#` "
                    "instead of Greek letters like α, β, λ, δ, π, −, ∞) or OCR noise.\n"
                    "Look carefully at the image and rewrite its visible text labels, math expressions, axis values, "
                    "and equations accurately using clean Unicode math (α, β, λ, δ, π, γ, −, ∞, ∑).\n"
                    "Rules:\n"
                    "- Preserve ALL real words/labels shown in the diagram verbatim (only fix corrupted symbols/numbers/equations).\n"
                    "- Do NOT drop text labels or invent variables not visible in the image.\n"
                    "- Output ONLY the cleaned diagram/equation text, concisely.\n"
                    f"Draft OCR text from PDF: {draft[:350]}\n"
                )
                try:
                    fixed = call_gemma3_vision_bytes(img_path.read_bytes(), prompt, vision_cache, cache_path)
                    if fixed:
                        stats["vision_repairs"] += 1
                        return f"{img_md}\n<!-- Start of picture text -->\n{fixed}\n<!-- End of picture text -->\n"
                except Exception:
                    pass

        # Deterministic PDF TeX 2D repair strictly on localized math equation blocks
        if is_tight and _should_run_det2d(pic_body, has_sym_ttf, page, rect):
            det_eq = reconstruct_region_2d(doc, page, rect, font_tables)
            if _is_valid_det_repair(det_eq, pic_body):
                stats["det_2d_repairs"] += 1
                return f"{img_md}\n<!-- Start of picture text -->\n{det_eq}\n<!-- End of picture text -->\n"

        cleaned_fallback = repair_inline_prose_artifacts(pic_body.replace("<br>", " "))
        return f"{img_md}\n<!-- Start of picture text -->\n{cleaned_fallback}\n<!-- End of picture text -->\n"

    repaired = pattern.sub(_repl, raw_md)
    repaired = repair_inline_prose_artifacts(repaired)
    return repaired, stats
