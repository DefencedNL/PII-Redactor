"""Excel (.xlsx/.xlsm) redaction by editing the workbook XML directly.

Only the text that needs changing is touched, so styles, charts, images, pivot layouts and
macros survive (libraries like openpyxl drop several of those on save).

Text for the model is built row by row, cells separated by tabs (the model then reads
"Maria<TAB>Jensen" as one name; split_spans cuts such matches back into one per cell). Every cell
occurrence remembers where its text lives:
  - shared string (xl/sharedStrings.xml): edited in place, so every cell using it changes;
    edits coming from different cells are merged first
  - inline string: edited in place
  - number / cached formula result: rewritten; a number becomes a text placeholder and turns
    back into a number on restore
Cell comments (classic and threaded) are included. History and author metadata are stripped
(see office_history.py).
"""
import io
import re
import zipfile

from lxml import etree

from .office_history import scrub

NS = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
REL_NS = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
PKG_REL_NS = "http://schemas.openxmlformats.org/package/2006/relationships"
TC_NS = "http://schemas.microsoft.com/office/spreadsheetml/2018/threadedcomments"
XML_SPACE = "{http://www.w3.org/XML/1998/namespace}space"
q = lambda tag: f"{{{NS}}}{tag}"
HF_TAGS = ("oddHeader", "oddFooter", "evenHeader", "evenFooter", "firstHeader", "firstFooter")
# header/footer format codes: &L &C &R sections, &"Font,Style", &12 size, &KRRGGBB colour, &P page, &D date, && ...
HF_CODE = re.compile(r'&(?:"[^"]*"|K[0-9A-Fa-f]{6}|\d+|.)')
# numbers Excel can hold exactly: no leading zero (phone numbers like 0612... must stay text), <= 15 digits
PLAIN_NUMBER = re.compile(r"-?(?:0|[1-9]\d{0,14})(?:\.\d+)?")


def _segments(parent):
    """Editable <t> nodes of a rich/plain string element, skipping phonetic guides (<rPh>)."""
    out = []
    for child in parent:
        if child.tag == q("t"):
            out.append(child)
        elif child.tag == q("r"):
            out.extend(t for t in child if t.tag == q("t"))
    return out


def _joined(segments):
    return "".join(t.text or "" for t in segments)


def _edit_segments(segments, edits):
    """Apply (a, b, replacement) edits, offsets in the joined text, to <t> nodes (formatting kept)."""
    for a, b, repl in sorted(edits, reverse=True):
        pos, placed = 0, False
        for t in segments:
            txt = t.text or ""
            s, e = pos, pos + len(txt)
            pos = e
            if e <= a or s >= b:
                continue
            la, lb = max(a, s) - s, min(b, e) - s
            t.text = txt[:la] + ("" if placed else repl) + txt[lb:]
            t.set(XML_SPACE, "preserve")
            placed = True


def _edit_text(text, edits):
    for a, b, repl in sorted(edits, reverse=True):
        text = text[:a] + repl + text[b:]
    return text


def _merge(edits):
    """Union overlapping edits of one shared string coming from different cells."""
    merged = []
    for a, b, repl in sorted(set(edits)):
        if merged and a < merged[-1][1]:
            pa, pb, prepl = merged[-1]
            merged[-1] = (pa, max(pb, b), prepl)
        else:
            merged.append((a, b, repl))
    return merged


class XlsxText:
    def __init__(self, data: bytes):
        try:
            self.zip = zipfile.ZipFile(io.BytesIO(data))
        except zipfile.BadZipFile:
            raise ValueError("not a valid .xlsx file (old .xls files aren't supported; save as .xlsx)")
        self.names = self.zip.namelist()
        if "xl/workbook.xml" not in self.names:
            raise ValueError("not an Excel workbook")
        self.parts = {}  # part name -> parsed XML, for every part we may modify
        self.units = []  # (start, end, kind, ref) in text order
        parts_text, pos = [], 0

        def emit(text, kind, ref, sep):
            nonlocal pos
            if parts_text:
                parts_text.append(sep)
                pos += len(sep)
            self.units.append((pos, pos + len(text), kind, ref))
            parts_text.append(text)
            pos += len(text)

        self.shared = []
        if "xl/sharedStrings.xml" in self.names:
            self.shared = [_segments(si) for si in self._load("xl/sharedStrings.xml").findall(q("si"))]

        for sheet_path in self._sheet_paths():
            first_in_sheet = True
            for row in self._load(sheet_path).iter(q("row")):
                first_in_row = True
                for c in row.findall(q("c")):
                    t, v = c.get("t", "n"), c.find(q("v"))
                    if t == "s" and v is not None and (v.text or "").strip().isdigit():
                        idx = int(v.text)
                        if idx >= len(self.shared):
                            continue
                        text, kind, ref = _joined(self.shared[idx]), "shared", idx
                    elif t == "inlineStr" and c.find(q("is")) is not None:
                        text, kind, ref = _joined(_segments(c.find(q("is")))), "inline", c
                    elif t in ("n", "str") and v is not None and v.text:
                        text, kind, ref = v.text, "value", c
                    else:
                        continue  # booleans, errors, empty cells
                    if not text.strip():
                        continue
                    emit(text, kind, ref, "\n\n" if first_in_sheet else "\n" if first_in_row else "\t")
                    first_in_sheet = first_in_row = False
            # page header/footer (printing): text between the format codes, e.g. '&LPrepared by X&RPage &P'
            for hf in self._load(sheet_path).iter(*[q(t) for t in HF_TAGS]):
                raw, last = hf.text or "", 0
                for m in list(HF_CODE.finditer(raw)) + [None]:
                    a, b = (m.start(), m.end()) if m else (len(raw), len(raw))
                    if raw[last:a].strip():
                        emit(raw[last:a], "hf", (hf, last), "\n\n")
                    last = b

        for name in sorted(self.names):
            if re.fullmatch(r"xl/(?:comments/)?comments?\d*\.xml", name):
                for text_el in self._load(name).iter(q("text")):
                    segs = _segments(text_el)
                    if _joined(segs).strip():
                        emit(_joined(segs), "segs", segs, "\n\n")
            elif name.startswith("xl/threadedComments/") and name.endswith(".xml"):
                for text_el in self._load(name).iter(f"{{{TC_NS}}}text"):
                    if (text_el.text or "").strip():
                        emit(text_el.text, "plain", text_el, "\n\n")

        self.text = "".join(parts_text)
        risky = [n for n in self.names if n.startswith(("xl/pivotCache/", "xl/externalLinks/"))]
        self.warning = ("warning: workbook has pivot caches or external links, which can keep copies of the "
                        "original data; check or remove them before sharing" if risky else "")

    def _load(self, name):
        if name not in self.parts:
            self.parts[name] = etree.fromstring(self.zip.read(name))
        return self.parts[name]

    def _sheet_paths(self):
        """Worksheet part names in workbook (tab) order."""
        wb = etree.fromstring(self.zip.read("xl/workbook.xml"))
        rels = etree.fromstring(self.zip.read("xl/_rels/workbook.xml.rels"))
        targets = {r.get("Id"): r.get("Target") for r in rels.iter(f"{{{PKG_REL_NS}}}Relationship")}
        paths = []
        for sheet in wb.iter(q("sheet")):
            target = targets.get(sheet.get(f"{{{REL_NS}}}id"), "")
            path = target.lstrip("/") if target.startswith("/") else "xl/" + target
            if path in self.names and "worksheets/" in path:
                paths.append(path)
        return paths

    def split_spans(self, spans):
        """Cut matches that run over several cells into one match per cell, so each cell gets its
        own placeholder and is restored on its own."""
        out = []
        for s in spans:
            pieces = [(max(s["start"], a), min(s["end"], b)) for a, b, _, _ in self.units if b > s["start"] and a < s["end"]]
            for a, b in pieces:
                if self.text[a:b].strip():
                    out.append({**s, "start": a, "end": b, "text": self.text[a:b]})
        return out

    def _edit(self, spans, key):
        """Collect edits per cell / shared string, then apply them. Returns {id(cell): (cell, edits)} for cells."""
        shared_edits, edits = {}, {}
        for s in spans:
            placed = False
            for start, end, kind, ref in self.units:
                if end <= s["start"] or start >= s["end"]:
                    continue
                # the replacement goes into the first cell the span touches; later cells only lose text
                e = (max(s["start"], start) - start, min(s["end"], end) - start, "" if placed else s[key])
                placed = True
                if kind == "shared":
                    shared_edits.setdefault(ref, []).append(e)
                else:
                    edits.setdefault(id(ref), (kind, ref, []))[2].append(e)
        for idx, es in shared_edits.items():
            _edit_segments(self.shared[idx], _merge(es))
        hf_edits = {}
        for kind, ref, es in edits.values():
            if kind == "hf":  # several text pieces of one header string: edit the string once, right to left
                el, offset = ref
                hf_edits.setdefault(id(el), (el, []))[1].extend((a + offset, b + offset, r) for a, b, r in es)
                continue
            if kind == "segs":
                _edit_segments(ref, es)
            elif kind == "plain":
                ref.text = _edit_text(ref.text or "", es)
            elif kind == "inline":
                segs = _segments(ref.find(q("is")))
                whole_placeholder = len(es) == 1 and es[0][:2] == (0, len(_joined(segs)))
                _edit_segments(segs, es)
                new = _joined(segs)
                # restore: a cell that held only a placeholder and now holds a plain number was a number
                if key == "value" and whole_placeholder and len(segs) == 1 and PLAIN_NUMBER.fullmatch(new):
                    self._set_number(ref, new)
            else:  # "value": number or cached formula result
                self._set_text(ref, _edit_text(ref.find(q("v")).text or "", es))
        for el, es in hf_edits.values():
            # a placeholder or value containing "&" would read as a format code; "&&" is a literal "&"
            el.text = _edit_text(el.text or "", [(a, b, r.replace("&", "&&")) for a, b, r in es])

    @staticmethod
    def _set_text(c, text):
        if c.find(q("f")) is not None:  # formula: only its cached result changes
            c.find(q("v")).text = text
            c.set("t", "str")
            return
        for child in list(c):
            if child.tag in (q("v"), q("is")):
                c.remove(child)
        c.set("t", "inlineStr")
        t = etree.SubElement(etree.SubElement(c, q("is")), q("t"))
        t.text = text
        t.set(XML_SPACE, "preserve")

    @staticmethod
    def _set_number(c, text):
        for child in list(c):
            if child.tag in (q("v"), q("is")):
                c.remove(child)
        c.attrib.pop("t", None)
        etree.SubElement(c, q("v")).text = text

    def _write(self):
        out = io.BytesIO()
        with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as zf:
            for info in self.zip.infolist():
                if info.filename in self.parts:
                    data = etree.tostring(self.parts[info.filename], xml_declaration=True, encoding="UTF-8", standalone=True)
                else:
                    data = self.zip.read(info.filename)
                zf.writestr(info, data, compress_type=zipfile.ZIP_DEFLATED)
        return out.getvalue()

    def apply(self, spans) -> bytes:
        """Redact. spans: dicts with start, end, placeholder."""
        self._edit(spans, "placeholder")
        # who wrote the comments is personal data by definition: always cleared
        for name in self.names:
            if re.fullmatch(r"xl/(?:comments/)?comments?\d*\.xml", name):
                for author in self._load(name).iter(q("author")):
                    author.text = ""
            elif name.startswith("xl/persons/") and name.endswith(".xml"):
                for person in self._load(name).iter():
                    for attr in ("displayName", "userId"):
                        if person.get(attr) is not None:
                            person.set(attr, "")
        return scrub(self._write())  # thumbnail, revision log, authors, save folder, ...

    def restore(self, spans) -> bytes:
        """Unredact. spans: dicts with start, end, value."""
        self._edit(spans, "value")
        return self._write()
