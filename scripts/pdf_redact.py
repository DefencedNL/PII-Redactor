"""Extract text from a PDF, redact it for real (text removed, not just covered), and restore it.

Redaction is character-precise: text is rebuilt from PyMuPDF's per-character boxes, so only
the detected characters are removed ("Tel:" in "Tel:+4520123456" stays). Each redacted run
becomes a grey box with the placeholder written on top as real, searchable text.

For an exact restore, the redacted PDF carries an embedded file (LAYOUT_NAME) recording, per
redacted word, its position, font, size and colour. It holds no text. Restore puts every
word back exactly there, which handles headings, justified text and multi-line values.
Without that file (e.g. the PDF was re-saved by another tool) restore falls back to copying
the style of the neighbouring text.

Needs PyMuPDF < 2: 2.2 (MuPDF 1.28) shifts the text after a redaction a few points left,
sliding it under the redaction box. See requirements.txt.
"""
import json

import pymupdf

GREY = (0.85, 0.85, 0.85)
FONT = "helv"
LAYOUT_NAME = "pii-redactor-layout.json"
TEXT_FLAGS = pymupdf.TEXTFLAGS_RAWDICT & ~pymupdf.TEXT_PRESERVE_LIGATURES  # "ﬁ" -> "f" + "i"


def _write_fitted(page, box, text, line_height):
    """Write text centred vertically in box, shrunk to fit its width, sized like the original line."""
    width_at_1pt = pymupdf.get_text_length(text, fontname=FONT, fontsize=1) or 1
    size = max(min(line_height / 1.4, (box.width - 1) / width_at_1pt), 3)
    baseline = pymupdf.Point(box.x0 + 0.5, (box.y0 + box.y1) / 2 + size * 0.35)
    page.insert_text(baseline, text, fontname=FONT, fontsize=size, color=(0, 0, 0))


def _norm_font(name):
    """'ABCDEF+Nimbus Sans-Regular' / 'NimbusSans' / 'ArialMT' -> 'nimbussans' / 'arial'."""
    name = name.split("+", 1)[-1] if len(name) > 7 and name[6] == "+" else name
    n = "".join(ch for ch in name.lower() if ch.isalnum())
    for suffix in ("regular", "roman", "normal", "book", "psmt", "mt"):
        if n.endswith(suffix) and len(n) > len(suffix) + 2:
            n = n[: -len(suffix)]
            break
    return n


def _find_font(fonts, name):
    key = _norm_font(name)
    if key in fonts:
        return fonts[key]
    # e.g. 'Calibri' vs 'CalibriRegular'; but never swap weights/styles ('NimbusSans' for 'NimbusSansBold':
    # a font only used by redacted text is dropped from the redacted PDF, so its sibling may be all that's left)
    style_words = ("bold", "italic", "oblique", "light", "black", "heavy", "medium", "semi", "demi", "thin", "condensed")
    near = [k for k in fonts if (k.startswith(key) or key.startswith(k))
            and not any(w in (k[len(key):] if k.startswith(key) else key[len(k):]) for w in style_words)]
    return fonts[min(near, key=lambda k: abs(len(k) - len(key)))] if near else None


def _base14_for(font_name, flags):
    """Closest built-in font when the original isn't embedded or lacks glyphs."""
    n = font_name.lower()
    bold = bool(flags & 16) or any(w in n for w in ("bold", "black", "heavy", "semibold"))
    italic = bool(flags & 2) or "italic" in n or "oblique" in n
    if any(w in n for w in ("courier", "mono", "consolas", "menlo")):
        family = ("cour", "coit", "cobo", "cobi")
    elif "sans" not in n and any(w in n for w in (
            "times", "serif", "georgia", "garamond", "cambria", "roman", "antiqua", "palatino", "charis",
            "minion", "caslon", "baskerville", "libertine", "tinos", "bookman", "century", "constantia")):
        family = ("tiro", "tiit", "tibo", "tibi")
    else:
        family = ("helv", "heit", "hebo", "hebi")
    return family[bold * 2 + italic]


def _is_our_grey(drawing):
    fill = drawing.get("fill")
    return fill is not None and all(abs(a - b) < 0.02 for a, b in zip(fill, GREY))


def _erase(page, text_rects, grey_rects):
    """Remove text inside text_rects (exact boxes, so neighbours survive), then our grey boxes.

    Two passes because the grey box has an outline that sticks out of its rectangle: removing
    graphics needs a slightly larger box, which must not be allowed to touch any text.
    """
    if text_rects:
        for r in text_rects:
            page.add_redact_annot(r, fill=False)
        page.apply_redactions(images=pymupdf.PDF_REDACT_IMAGE_NONE, graphics=pymupdf.PDF_REDACT_LINE_ART_NONE)
    if grey_rects:
        for r in grey_rects:
            page.add_redact_annot(r + (-2, -2, 2, 2), fill=False)
        page.apply_redactions(images=pymupdf.PDF_REDACT_IMAGE_NONE, text=pymupdf.PDF_REDACT_TEXT_NONE,
                              graphics=pymupdf.PDF_REDACT_LINE_ART_REMOVE_IF_COVERED)


def _rgb(c):
    return (c >> 16 & 255) / 255, (c >> 8 & 255) / 255, (c & 255) / 255


def _band(rect):
    """Shrink a glyph box so a redaction can't touch other lines or neighbouring characters.

    Glyph boxes span the font's full ascent+descent (often taller than the line spacing) and
    PyMuPDF removes every character a redaction box overlaps.
    """
    inset = rect.height * 0.2
    return pymupdf.Rect(rect.x0 + 0.3, rect.y0 + inset, rect.x1 - 0.3, rect.y1 - inset)


class PdfText:
    def __init__(self, data: bytes):
        self.doc = pymupdf.open(stream=data, filetype="pdf")
        if self.doc.needs_pass:
            raise ValueError("PDF is password protected")
        # one entry per character of self.text (None for the separators we add)
        self.chars = []  # dict(page, line, rect, font, size, color, flags, y) | None
        parts = []
        for page in self.doc:
            for block in page.get_text("rawdict", flags=TEXT_FLAGS, sort=True)["blocks"]:
                for li, line in enumerate(block.get("lines", [])):
                    if parts:
                        parts.append("\n")
                        self.chars.append(None)
                    key = (page.number, block["number"], li)
                    for span in line["spans"]:
                        style = {"font": span["font"], "size": span["size"], "color": span["color"],
                                 "flags": span["flags"], "y": span["origin"][1]}
                        for ch in span["chars"]:
                            parts.append(ch["c"])
                            self.chars.append({"page": page.number, "line": key, "rect": pymupdf.Rect(ch["bbox"]), **style})
        self.text = "".join(parts)
        if not self.text.strip():
            raise ValueError("PDF has no selectable text (scanned image?); OCR it first")

    # ---- shared helpers -------------------------------------------------

    def _runs(self, start, end):
        """Characters of [start, end) as runs (one per line piece) of words (lists of char dicts)."""
        runs, word, prev = [], [], None
        for i in range(start, min(end, len(self.chars))):
            c = self.chars[i]
            if c is None or self.text[i].isspace():
                if word:
                    runs[-1].append(word)
                    word = []
                continue
            # new run on another line, or a big jump (table columns sharing one text line)
            if prev is None or c["line"] != prev["line"] or c["rect"].x0 - prev["rect"].x1 > c["size"] * 1.5 \
                    or c["rect"].x0 < prev["rect"].x0 - 1:
                if word:
                    runs[-1].append(word)
                    word = []
                runs.append([])
            word.append(c)
            prev = c
        if word:
            runs[-1].append(word)
        return [r for r in runs if r]

    @staticmethod
    def _run_box(run):
        box = pymupdf.Rect(run[0][0]["rect"])
        for word in run:
            for c in word:
                box |= c["rect"]
        return box

    def _save(self):
        # metadata (author, title, ...) can itself contain personal data
        self.doc.set_metadata({})
        self.doc.del_xml_metadata()
        return self.doc.tobytes(garbage=3, deflate=True)

    def _embedded_fonts(self):
        """normalized font name -> (xref, font buffer) for every embedded font in the document."""
        if not hasattr(self, "_fonts"):
            self._fonts, seen = {}, set()
            for page in self.doc:
                for xref, *_ in page.get_fonts(full=True):
                    if xref in seen:
                        continue
                    seen.add(xref)
                    try:
                        _, _, _, buf = self.doc.extract_font(xref)
                        if buf:
                            self._fonts[_norm_font(pymupdf.Font(fontbuffer=buf).name)] = (xref, buf)
                    except Exception:
                        pass
        return self._fonts

    def _font_for(self, page, style, text, inserted):
        """(fontname usable on page, Font) for a style: the original embedded font if it has every
        glyph needed (embedded fonts are often subsets), else the closest built-in font."""
        emb = _find_font(self._embedded_fonts(), style["font"])
        if emb:
            font = pymupdf.Font(fontbuffer=emb[1])
            if all(font.has_glyph(ord(ch)) for ch in text if not ch.isspace()):
                name = f"R{emb[0]}"
                if (page.number, name) not in inserted:
                    page.insert_font(fontname=name, fontbuffer=emb[1])
                    inserted.add((page.number, name))
                return name, font
        name = _base14_for(style["font"], style["flags"])
        return name, pymupdf.Font(name)

    def _write_word(self, page, x, style, text, max_width, inserted):
        fontname, font = self._font_for(page, style, text, inserted)
        size = style["size"]
        width = font.text_length(text, fontsize=size)
        if max_width and width > max_width * 1.08:  # e.g. fallback font wider than the original
            size *= max_width * 1.08 / width
        page.insert_text(pymupdf.Point(x, style["y"]), text, fontname=fontname, fontsize=size, color=_rgb(style["color"]))

    # ---- redact ---------------------------------------------------------

    def apply(self, spans) -> bytes:
        """Redact. spans: dicts with start, end, placeholder."""
        labels, layout = {}, []
        for s in spans:
            runs = self._runs(s["start"], s["end"])
            if not runs:
                continue
            boxes = [self._run_box(r) for r in runs]
            label_i = max(range(len(runs)), key=lambda i: boxes[i].width)
            pieces = []
            for i, (run, box) in enumerate(zip(runs, boxes)):
                page_no = run[0][0]["page"]
                band = _band(box)
                self.doc[page_no].add_redact_annot(band, fill=GREY)
                if i == label_i:
                    labels.setdefault(page_no, []).append((band, s["placeholder"], box.height))
                pieces.append({
                    "page": page_no, "box": [round(v, 2) for v in band],
                    # where each word started and how it looked; no characters are stored
                    "words": [{"x": round(w[0]["rect"].x0, 2), "y": round(w[0]["y"], 2), "font": w[0]["font"],
                               "size": round(w[0]["size"], 2), "color": w[0]["color"], "flags": w[0]["flags"]}
                              for w in run],
                })
            layout.append({"placeholder": s["placeholder"], "label": label_i, "pieces": pieces})
        for page in self.doc:
            if page.first_annot is None and page.number not in labels:
                continue
            page.apply_redactions(images=pymupdf.PDF_REDACT_IMAGE_NONE)
            # Written after redacting (not as annotation text, which PyMuPDF silently drops when
            # it decides the line doesn't fit), so the placeholder is always there as real text.
            for band, text, line_h in labels.get(page.number, []):
                _write_fitted(page, band, text, line_h)
        if LAYOUT_NAME in self.doc.embfile_names():
            self.doc.embfile_del(LAYOUT_NAME)
        if layout:
            self.doc.embfile_add(LAYOUT_NAME, json.dumps({"version": 1, "groups": layout}).encode(),
                                 desc="PII redactor: positions and fonts of redacted words (no text), used to unredact")
        return self._save()

    # ---- restore --------------------------------------------------------

    def _layout(self):
        if LAYOUT_NAME not in self.doc.embfile_names():
            return []
        try:
            return json.loads(self.doc.embfile_get(LAYOUT_NAME)).get("groups", [])
        except Exception:
            return []

    @staticmethod
    def _neighbour_style(page_spans, box, avoid):
        """Fallback style: the original text closest to box, same line first, else nearest on the page."""
        cy = (box.y0 + box.y1) / 2
        candidates = [s for s in page_spans if s["text"].strip()
                      and not any(pymupdf.Rect(s["bbox"]).intersects(a) for a in avoid)]
        if not candidates:
            return None
        same_line = [s for s in candidates if s["bbox"][1] <= cy <= s["bbox"][3]]
        pool = same_line or candidates
        dist = lambda s: (min(abs(s["bbox"][2] - box.x0), abs(s["bbox"][0] - box.x1))
                          if same_line else abs((s["bbox"][1] + s["bbox"][3]) / 2 - cy))
        s = min(pool, key=dist)
        return {"font": s["font"], "size": s["size"], "color": s["color"], "flags": s["flags"],
                "y": s["origin"][1] if same_line else None}

    def restore(self, spans) -> bytes:
        """Unredact. spans: dicts with start, end, value (the placeholder's location in self.text)."""
        groups = self._layout()
        used = set()
        removals = {}  # page_no -> [rect]
        writes = []    # (page_no, x, style, text, max_width)
        fallback = []  # (page_no, box, value, line_h)

        for s in spans:
            chars = [c for c in self.chars[s["start"]:s["end"]] if c]
            if not chars:
                continue
            box = self._run_box([chars])
            page_no, center = chars[0]["page"], box.tl + (box.br - box.tl) * 0.5
            group = next((i for i, g in enumerate(groups) if i not in used and g["placeholder"] == s["placeholder"]
                          and g["pieces"][g["label"]]["page"] == page_no
                          and (pymupdf.Rect(g["pieces"][g["label"]]["box"]) + (-1, -1, 1, 1)).contains(center)), None)
            if group is None:
                drawn = next((d["rect"] for d in self.doc[page_no].get_drawings()
                              if _is_our_grey(d) and d["rect"].contains(center)), _band(box))
                removals.setdefault(page_no, []).append(drawn)
                fallback.append((page_no, drawn, s["value"], box.height))
                continue
            used.add(group)
            pieces = groups[group]["pieces"]
            for p in pieces:
                removals.setdefault(p["page"], []).append(pymupdf.Rect(p["box"]))
            # one value word per recorded word slot; extra value words go into the last slot
            slots = [(p, j) for p in pieces for j in range(len(p["words"]))]
            words = s["value"].split()
            if len(words) > len(slots):
                words = words[:len(slots) - 1] + [" ".join(words[len(slots) - 1:])]
            for k, word in enumerate(words):
                p, j = slots[k]
                slot = p["words"][j]
                nxt = p["words"][j + 1]["x"] if j + 1 < len(p["words"]) and k + 1 < len(words) else None
                max_w = (nxt if nxt is not None else p["box"][2] + 0.3) - slot["x"]
                writes.append((p["page"], slot["x"], slot, word, max_w))

        pages = set(removals) | {w[0] for w in writes}
        inserted = set()
        for page_no in sorted(pages):
            page = self.doc[page_no]
            page_fallback = [f for f in fallback if f[0] == page_no]
            if page_fallback:  # read surrounding styles before the placeholders are removed
                page_spans = [sp for b in page.get_text("dict")["blocks"] for l in b.get("lines", []) for sp in l["spans"]]
                avoid = removals.get(page_no, [])
                page_fallback = [(f, self._neighbour_style(page_spans, f[1], avoid)) for f in page_fallback]
            rects = removals.get(page_no, [])
            _erase(page, rects, rects)
            for pn, x, style, text, max_w in writes:
                if pn == page_no:
                    self._write_word(page, x, style, text, max_w, inserted)
            for (_, box, value, line_h), style in page_fallback:
                if style is None:
                    _write_fitted(page, box, value, line_h)
                    continue
                if style["y"] is None:
                    style = {**style, "y": (box.y0 + box.y1) / 2 + style["size"] * 0.35}
                self._write_word(page, box.x0, style, value, box.width, inserted)

        # leftover empty grey boxes (e.g. continuation lines when there was no layout record);
        # graphics only, so no text can be lost here
        for page in self.doc:
            empty = [d["rect"] for d in page.get_drawings()
                     if _is_our_grey(d) and not page.get_textbox(d["rect"]).strip()]
            _erase(page, [], empty)
        if LAYOUT_NAME in self.doc.embfile_names():
            self.doc.embfile_del(LAYOUT_NAME)
        return self._save()
