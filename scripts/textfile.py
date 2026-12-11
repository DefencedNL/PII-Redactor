"""Plain-text files of any kind (csv, json, md, xml, log, ...): detect, redact, restore.

Files are recognised by content, not extension: anything that decodes as text without binary
bytes is accepted. The original encoding, BOM and line endings are written back unchanged.
"""
import codecs
import csv
import io
import json

SAMPLE = 64 * 1024


def sniff(data: bytes):
    """-> (text, encoding) if data is readable text, else None."""
    if data.startswith(codecs.BOM_UTF8):
        enc = "utf-8-sig"
    elif data.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
        enc = "utf-16"
    else:
        if b"\x00" in data[:SAMPLE]:
            return None  # binary (images, office files, executables, ...)
        enc = "utf-8"
    try:
        return data.decode(enc), enc
    except UnicodeDecodeError:
        pass
    text = data.decode("cp1252", errors="replace")
    sample = text[:SAMPLE]
    bad = sum(1 for ch in sample if ch == "�" or (ord(ch) < 32 and ch not in "\r\n\t\f"))
    if sample and bad / len(sample) > 0.02:
        return None
    return text, "cp1252"


def _json_string_ranges(text):
    """[(start, end)] of every string literal (quotes included) in JSON-ish text."""
    ranges, i, n = [], 0, len(text)
    while i < n:
        if text[i] == '"':
            start, i = i, i + 1
            while i < n and text[i] != '"':
                i += 2 if text[i] == "\\" else 1
            ranges.append((start, i + 1))
        i += 1
    return ranges


class TextFile:
    def __init__(self, data: bytes, ext: str = ""):
        found = sniff(data)
        if found is None:
            raise ValueError("binary file, not readable as text")
        self.text, self.encoding = found
        self.ext = ext.lower().lstrip(".")
        self.warning = ""

    def _replace(self, spans, key):
        text = self.text
        strings = _json_string_ranges(text) if self.ext == "json" else None
        for s in sorted(spans, key=lambda s: s["start"], reverse=True):
            repl = s[key]
            # a bare JSON value (number, true/false) replaced by text must become a string to stay valid JSON
            if strings is not None and not any(a < s["start"] and s["end"] < b for a, b in strings):
                repl = json.dumps(repl, ensure_ascii=False)
            text = text[:s["start"]] + repl + text[s["end"]:]
        return text

    def _check(self, before, after):
        """Warn when redaction changed the structure of a CSV/TSV or JSON file."""
        if self.ext == "json":
            try:
                json.loads(before)
            except ValueError:
                return ""
            try:
                json.loads(after)
            except ValueError as e:
                return f"warning: redacted file is no longer valid JSON ({e.msg})"
        if self.ext in ("csv", "tsv"):
            try:
                dialect = csv.excel_tab if self.ext == "tsv" else csv.Sniffer().sniff(before[:SAMPLE], ",;\t|")
            except csv.Error:
                dialect = csv.excel
            shape = lambda t: [len(r) for r in csv.reader(io.StringIO(t), dialect)]
            if shape(before) != shape(after):
                return "warning: column layout changed after redaction"
        return ""

    def apply(self, spans) -> bytes:
        """Redact. spans: dicts with start, end, placeholder."""
        out = self._replace(spans, "placeholder")
        self.warning = self._check(self.text, out)
        return out.encode(self.encoding)

    def restore(self, spans) -> bytes:
        """Unredact. spans: dicts with start, end, value."""
        return self._replace(spans, "value").encode(self.encoding, errors="replace")
