"""Web wrapper around the GLiNER2 PII redactor.

Run:  .venv/bin/python app.py   then open http://localhost:8765

Environment: PORT (8765), HOST (127.0.0.1), DEVICE (auto | cuda | cuda:1 | cpu),
             BLOCKLIST_FILE (blocklist.txt), BLOCKLIST_REQUIRED (1 = refuse to redact if the file is missing),
             ALLOWLIST_FILE (allowlist.txt, terms the model must never redact),
             MODEL_ID (fastino/gliner2-privacy-filter-PII-multi, or a local path to another checkpoint)
"""
from pathlib import Path

import base64
import json
import os
import re
import threading
from datetime import datetime
from urllib.parse import quote

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, Response
from pydantic import BaseModel, Field
from gliner2 import GLiNER2

from scripts.docx_redact import DocxText
from scripts.pdf_redact import PdfText
from scripts.textfile import TextFile
from scripts.xlsx_redact import XlsxText
from scripts.unredact import find_placeholders, parse_mapping, restore_text
from scripts import bulk
import mimetypes

DOCX_MIME = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"

MODEL_ID = os.environ.get("MODEL_ID", "fastino/gliner2-privacy-filter-PII-multi")


def pick_device():
    """DEVICE=auto (default) uses the NVIDIA GPU when PyTorch can see one, otherwise the CPU."""
    import torch
    wanted = os.environ.get("DEVICE", "auto").strip().lower() or "auto"
    if wanted == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if wanted.startswith("cuda") and not torch.cuda.is_available():
        raise SystemExit(f"DEVICE={wanted} but PyTorch sees no CUDA GPU (driver / --gpus / NVIDIA container toolkit?)")
    return wanted


DEVICE = pick_device()
model = GLiNER2.from_pretrained(MODEL_ID, map_location=DEVICE)
model.eval()


def device_info():
    import torch
    if DEVICE.startswith("cuda"):
        return f"{DEVICE} ({torch.cuda.get_device_name(torch.device(DEVICE))})"
    return "cpu"


print(f"PII redactor: model on {device_info()}", flush=True)
MODEL_LOCK = threading.Lock()

app = FastAPI(title="PII Redactor")


class RedactRequest(BaseModel):
    text: str
    labels: list[str]
    threshold: float = Field(0.5, ge=0.0, le=1.0)
    always: list[str] = []  # "term" or "term = label"


ALWAYS_LABEL = "always_redact"

# Server-side blocklist: always applied to every redaction, can't be changed from the page.
BLOCKLIST_FILE = Path(os.environ.get("BLOCKLIST_FILE", Path(__file__).parent / "blocklist.txt"))
BLOCKLIST_LABEL = "customer"
_blocklist = {"mtime": None, "terms": []}


def parse_always(lines, default_label=ALWAYS_LABEL, source="always"):
    """Lines like 'Defenced' or 'Defenced = company' -> [(term, label, source)]."""
    terms = []
    for line in lines:
        term, _, label = line.partition("=")
        term, label = term.strip(), label.strip() or default_label
        if term:
            terms.append((term, label, source))
    return terms


def load_blocklist():
    """Terms from BLOCKLIST_FILE, re-read whenever the file changes (no restart needed).

    A missing file means no blocklist. A file that exists but can't be read is an error:
    silently redacting without it would leak exactly the names it is meant to protect.
    """
    try:
        mtime = BLOCKLIST_FILE.stat().st_mtime
    except FileNotFoundError:
        if os.environ.get("BLOCKLIST_REQUIRED", "") in ("1", "true", "yes"):
            raise HTTPException(500, f"Blocklist {BLOCKLIST_FILE.name} is required but missing; refusing to redact without it")
        return []
    if mtime != _blocklist["mtime"]:
        try:
            lines = BLOCKLIST_FILE.read_text(encoding="utf-8-sig").splitlines()
        except Exception as e:
            reason = getattr(e, "strerror", None) or type(e).__name__  # no server paths in the response
            raise HTTPException(500, f"Blocklist {BLOCKLIST_FILE.name} exists but can't be read ({reason}); refusing to redact without it")
        lines = [l for l in (l.strip() for l in lines) if l and not l.startswith("#")]
        _blocklist.update(mtime=mtime, terms=parse_always(lines, BLOCKLIST_LABEL, "blocklist"))
    return _blocklist["terms"]


# Server-side allowlist: terms the model must never redact, even at high confidence
# (generic standards/frameworks/acronyms it otherwise mistakes for organizations).
# Unlike the blocklist, a missing or unreadable file fails open (nothing is allowlisted,
# so redaction proceeds as if it didn't exist) since that only over-redacts, never leaks.
ALLOWLIST_FILE = Path(os.environ.get("ALLOWLIST_FILE", Path(__file__).parent / "allowlist.txt"))
_allowlist = {"mtime": None, "terms": []}


def load_allowlist():
    """Terms from ALLOWLIST_FILE, re-read whenever the file changes (no restart needed)."""
    try:
        mtime = ALLOWLIST_FILE.stat().st_mtime
    except FileNotFoundError:
        return []
    if mtime != _allowlist["mtime"]:
        try:
            lines = ALLOWLIST_FILE.read_text(encoding="utf-8-sig").splitlines()
        except Exception as e:
            print(f"Allowlist {ALLOWLIST_FILE.name} exists but can't be read ({e}); ignoring it", flush=True)
            return _allowlist["terms"]
        lines = [l for l in (l.strip() for l in lines) if l and not l.startswith("#")]
        _allowlist.update(mtime=mtime, terms=lines)
    return _allowlist["terms"]


def add_to_allowlist(term):
    """Append term to ALLOWLIST_FILE unless an equivalent entry is already there."""
    term = term.strip()
    if not term:
        raise ValueError("Term cannot be empty")
    existing = load_allowlist()
    if any(t.casefold() == term.casefold() for t in existing):
        return existing
    try:
        with ALLOWLIST_FILE.open("a", encoding="utf-8") as f:
            f.write(f"{term}\n")
    except OSError as e:
        reason = getattr(e, "strerror", None) or type(e).__name__  # no server paths in the response
        raise HTTPException(500, f"Allowlist {ALLOWLIST_FILE.name} can't be written to ({reason}); "
                                  f"check the container can write to it (bind-mount ownership?)")
    return load_allowlist()


def remove_from_allowlist(term):
    """Delete every line matching term (case-insensitive), keeping comments/blank lines."""
    term_cf = term.strip().casefold()
    if not ALLOWLIST_FILE.exists():
        return []
    lines = ALLOWLIST_FILE.read_text(encoding="utf-8-sig").splitlines()
    kept = [l for l in lines if not l.strip() or l.strip().startswith("#") or l.strip().casefold() != term_cf]
    try:
        ALLOWLIST_FILE.write_text("\n".join(kept) + "\n", encoding="utf-8")
    except OSError as e:
        reason = getattr(e, "strerror", None) or type(e).__name__
        raise HTTPException(500, f"Allowlist {ALLOWLIST_FILE.name} can't be written to ({reason}); "
                                  f"check the container can write to it (bind-mount ownership?)")
    return load_allowlist()


# Common legal-entity suffixes: always optional at the end of a term, so one entry
# ("Novo Nordisk" or "Novo Nordisk A/S") catches the name with or without any of these.
COMPANY_SUFFIXES = [
    "B.V.", "BV", "N.V.", "NV", "A/S", "AG", "S.A.", "SA", "GmbH",
    "Ltd.", "Ltd", "Limited", "LLC", "LLP", "PLC", "Plc",
    "Inc.", "Inc", "Incorporated", "Corp.", "Corp", "Corporation",
    "Co.", "Company", "Group", "Holding", "Holdings",
]
_SUFFIX_NORM = {s.strip(".").upper() for s in COMPANY_SUFFIXES}
_SUFFIX_ALT = "|".join(re.escape(s) for s in sorted(COMPANY_SUFFIXES, key=len, reverse=True))


def _term_pattern(term):
    """Regex body (no boundary anchors) matching a term and its common variants.

    Words may be separated by any whitespace, hyphens, or nothing, so spacing,
    hyphenation and run-together drift ("Arbo Unie" / "Arbo-Unie" / "ArboUnie")
    all match the same entry. A trailing legal-entity suffix already written in
    the term (e.g. "A/S" in "Novo Nordisk A/S") is stripped from the required
    part and folded into the same optional-suffix group as every other known
    suffix, so the bare name and any suffixed form both match.
    """
    words = term.split()
    if len(words) > 1 and words[-1].strip(".").upper() in _SUFFIX_NORM:
        words = words[:-1]
    body = r"[\s\-]*".join(re.escape(w) for w in words)
    return rf"{body}(?:[\s\-]*(?:{_SUFFIX_ALT}))?"


def find_always(text, terms):
    """Case-insensitive whole-word matches, tolerant of spacing/hyphenation drift
    and common legal-entity suffixes (see _term_pattern)."""
    spans = []
    for term, label, source in terms:
        pattern = _term_pattern(term)
        for m in re.finditer(rf"(?<!\w){pattern}(?!\w)", text, re.IGNORECASE):
            spans.append({"start": m.start(), "end": m.end(), "label": label,
                          "text": m.group(), "score": None, "source": source})
    return spans


def is_allowed(span_text, allow_terms):
    """True if span_text (a model-detected entity) is entirely one allowlist term, e.g. a
    standard or framework name like "ISO 27001" the model otherwise mistakes for an organization."""
    span_text = span_text.strip()
    return any(re.fullmatch(_term_pattern(term), span_text, re.IGNORECASE) for term in allow_terms)


def merge_overlaps(text, spans):
    """Merge overlapping spans so every detected character is covered.

    The longest span names the label; on a tie the always-redact list wins, so its terms stay consistent.
    """
    # on a tie: blocklist label first, then the page's always-redact list, then the model
    rank = {"blocklist": 0, "always": 1}
    spans.sort(key=lambda s: (s["start"], -(s["end"] - s["start"]), rank.get(s["source"], 2)))
    merged = []
    for s in spans:
        last = merged[-1] if merged else None
        if last and s["start"] < last["end"]:
            if s["end"] - s["start"] > last["end"] - last["start"]:
                last.update(label=s["label"], score=s["score"], source=s["source"])
            last["end"] = max(last["end"], s["end"])
            last["text"] = text[last["start"]:last["end"]]
        else:
            merged.append(dict(s))
    return merged


def find_spans(text, labels, threshold, always=()):
    spans = []
    if labels:
        # _long variant chunks the text so documents beyond the model's context window are fully covered;
        # the lock keeps a bulk job and a page request from running inference at the same time
        with MODEL_LOCK:
            result = model.extract_entities_long(
                text, labels, threshold=threshold,
                include_spans=True, include_confidence=True,
            )
        allow_terms = load_allowlist()
        for label, items in result.get("entities", {}).items():
            for item in items:
                entity_text = text[item["start"]:item["end"]]
                if allow_terms and is_allowed(entity_text, allow_terms):
                    continue
                spans.append({
                    "start": item["start"],
                    "end": item["end"],
                    "label": label,
                    "text": entity_text,
                    "score": item.get("confidence"),
                    "source": "model",
                })
    spans += find_always(text, always)
    return merge_overlaps(text, spans)


class MappingBuilder:
    """Give each unique (label, value) a numbered placeholder like [PERSON_1].

    The same value always gets the same placeholder, numbered in order of appearance per label.
    One builder can be shared across many files (bulk), so placeholders stay consistent.
    """

    def __init__(self):
        self.mapping, self.counters = {}, {}

    def add(self, spans, file=None):
        for s in spans:  # spans are sorted by start
            # strip spaces/hyphens so spelling variants of the same term ("Van Dorp" / "VanDorp" /
            # "Van-Dorp") share one row instead of getting separate placeholder numbers
            key = (s["label"], re.sub(r"[\s\-]+", "", s["text"]).casefold())
            if key not in self.mapping:
                self.counters[s["label"]] = self.counters.get(s["label"], 0) + 1
                self.mapping[key] = {
                    "label": s["label"],
                    "placeholder": f"[{s['label'].upper()}_{self.counters[s['label']]}]",
                    "value": s["text"],
                    "count": 0, "scores": [], "variants": [], "files": [], "sources": set(),
                }
            m = self.mapping[key]
            m["count"] += 1
            if s["score"] is not None:
                m["scores"].append(s["score"])
            if s["text"] not in m["variants"]:
                m["variants"].append(s["text"])
            m["sources"].add(s["source"])
            if file and file not in m["files"]:
                m["files"].append(file)
            s["placeholder"] = m["placeholder"]
        return self

    def rows(self, with_files=False):
        out = []
        for m in self.mapping.values():
            row = {k: v for k, v in m.items() if k not in ("scores", "files", "sources")}
            row["min_score"] = min(m["scores"]) if m["scores"] else None
            row["max_score"] = max(m["scores"]) if m["scores"] else None
            # the allowlist only suppresses the model's own guesses, never blocklist/always
            # matches, so only offer "never redact" where every occurrence came from the model
            row["model_only"] = m["sources"] == {"model"}
            if with_files:
                row["files"] = m["files"]
            out.append(row)
        return out


def build_mapping(spans):
    return MappingBuilder().add(spans).rows()


def apply_redaction(text, spans):
    redacted = text
    for s in sorted(spans, key=lambda s: s["start"], reverse=True):
        redacted = redacted[:s["start"]] + s["placeholder"] + redacted[s["end"]:]
    return redacted


def run_redaction(text, labels, threshold, always=(), builder=None, file=None, splitter=None):
    """-> (spans with placeholders, mapping rows). Pass a shared builder to number across files.

    splitter: optional doc.split_spans, e.g. to cut matches that run over several spreadsheet cells.
    """
    labels = [l.strip() for l in labels if l.strip()]
    # the server blocklist is added here, so every path (page, files, bulk, direct API calls) applies it
    terms = parse_always(always) + load_blocklist()
    if not text.strip() or not (labels or terms):
        return [], []
    spans = find_spans(text, labels, threshold, terms)
    if splitter:
        spans = splitter(spans)
    if builder is None:
        return spans, build_mapping(spans)
    builder.add(spans, file)
    return spans, None


@app.post("/api/redact")
def redact(req: RedactRequest):
    spans, mapping = run_redaction(req.text, req.labels, req.threshold, req.always)
    return {"redacted": apply_redaction(req.text, spans), "entities": spans, "mapping": mapping}


FILE_TYPES = {
    "docx": (DocxText, DOCX_MIME),
    "pdf": (PdfText, "application/pdf"),
    "xlsx": (XlsxText, "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"),
    "xlsm": (XlsxText, "application/vnd.ms-excel.sheet.macroEnabled.12"),
}


def open_document(filename, data):
    """-> (doc, ext, mime). .docx/.pdf by extension; anything else that reads as text is a TextFile."""
    ext = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    if ext in FILE_TYPES:
        cls, mime = FILE_TYPES[ext]
        return cls(data), ext, mime
    doc = TextFile(data, ext)  # raises for binary files
    return doc, ext, mimetypes.guess_type(filename)[0] or "text/plain"


async def load_file(file: UploadFile):
    try:
        return open_document(file.filename or "file", await file.read())
    except Exception as e:
        raise HTTPException(400, f"Could not read {file.filename!r}: {e}")


def _out_name(filename, ext, suffix):
    stem = filename.rsplit(".", 1)[0] if ext else filename
    return f"{stem.removesuffix('_redacted')}_{suffix}" + (f".{ext}" if ext else "")


@app.post("/api/file/extract")
async def file_extract(file: UploadFile = File(...)):
    doc, _, _ = await load_file(file)
    return {"text": doc.text}


@app.post("/api/file/redact")
async def file_redact(file: UploadFile = File(...), labels: str = Form(...), threshold: float = Form(0.5),
                      always: str = Form("[]")):
    """Redact a .docx/.pdf/text file. Detection runs on the same text /api/file/extract returns."""
    doc, ext, mime = await load_file(file)
    spans, mapping = run_redaction(doc.text, json.loads(labels), threshold, json.loads(always),
                                   splitter=getattr(doc, "split_spans", None))
    return Response(
        doc.apply(spans),
        media_type=mime,
        headers={
            "Content-Disposition": f"attachment; filename*=UTF-8''{quote(_out_name(file.filename or 'document', ext, 'redacted'))}",
            "X-Redaction-Count": str(len(spans)),
            "X-Warning": quote(getattr(doc, "warning", "") or ""),
            # the lookup table needed to unredact this exact file
            "X-Mapping": base64.b64encode(json.dumps(mapping).encode()).decode(),
        },
    )


@app.post("/api/unredact")
async def unredact(mapping: str = Form(...), text: str | None = Form(None), file: UploadFile | None = File(None)):
    """Put original values back. Give the mapping (JSON/CSV/TSV text) plus either text or a redacted .docx/.pdf."""
    try:
        lookup = parse_mapping(mapping)
    except Exception as e:
        raise HTTPException(400, f"Could not read mapping: {e}")
    if file is None:
        spans, unknown = find_placeholders(text or "", lookup)
        return {"text": restore_text(text or "", spans), "restored": len(spans), "unknown": unknown}
    doc, ext, mime = await load_file(file)
    spans, unknown = find_placeholders(doc.text, lookup)
    if isinstance(doc, DocxText):  # DocxText.apply writes each span's "placeholder" field into the runs
        data = doc.apply([{**s, "placeholder": s["value"]} for s in spans])
    else:
        data = doc.restore(spans)
    return Response(data, media_type=mime, headers={
        "Content-Disposition": f"attachment; filename*=UTF-8''{quote(_out_name(file.filename or 'document', ext, 'restored'))}",
        "X-Restored-Count": str(len(spans)),
        "X-Unknown": json.dumps(unknown),
    })


@app.post("/api/bulk")
async def bulk_start(files: list[UploadFile] = File(...), labels: str = Form(...), threshold: float = Form(0.5),
                     always: str = Form("[]")):
    """Start a bulk job over many .docx/.pdf/text files and/or zips of them. Poll /api/bulk/{id}."""
    label_list, always_list = json.loads(labels), json.loads(always)
    try:
        entries, skipped = bulk.collect([(f.filename or "file", await f.read()) for f in files])
    except ValueError as e:
        raise HTTPException(400, str(e))
    if not entries:
        raise HTTPException(400, "No .docx, .pdf or text files found" + (f" ({len(skipped)} skipped)" if skipped else ""))

    def process(path, data, builder):
        doc, _, _ = open_document(path, data)
        spans, _ = run_redaction(doc.text, label_list, threshold, always_list, builder, path,
                                 splitter=getattr(doc, "split_spans", None))
        out = doc.apply(spans)
        return out, len(spans), getattr(doc, "warning", "")

    jid = bulk.start(entries, skipped, process, MappingBuilder)
    return {"job": jid, "total": len(entries), "skipped": len(skipped)}


@app.get("/api/bulk/{jid}")
def bulk_status(jid: str):
    st = bulk.status(jid)
    if st is None:
        raise HTTPException(404, "Unknown or expired job")
    return st


@app.get("/api/bulk/{jid}/download")
def bulk_download(jid: str):
    path = bulk.zip_path(jid)
    if path is None:
        raise HTTPException(404, "Job not finished, unknown or expired")
    return FileResponse(path, media_type="application/zip",
                        filename=f"redacted_{datetime.now():%Y%m%d_%H%M}.zip")


@app.get("/api/config")
def config():
    """What the page may know about the server config: only term counts, never the terms themselves."""
    return {
        "blocklist_terms": len(load_blocklist()), "blocklist_file": BLOCKLIST_FILE.name,
        "allowlist_terms": len(load_allowlist()), "allowlist_file": ALLOWLIST_FILE.name,
        "device": device_info(), "model_id": MODEL_ID,
    }


class AllowlistTerm(BaseModel):
    term: str


@app.get("/api/allowlist")
def allowlist_list():
    return {"terms": load_allowlist()}


@app.post("/api/allowlist")
def allowlist_add(req: AllowlistTerm):
    try:
        terms = add_to_allowlist(req.term)
    except ValueError as e:
        raise HTTPException(400, str(e))
    return {"terms": terms}


@app.post("/api/allowlist/remove")
def allowlist_remove(req: AllowlistTerm):
    return {"terms": remove_from_allowlist(req.term)}


@app.get("/allowlist", response_class=HTMLResponse)
def allowlist_page():
    return (Path(__file__).parent / "allowlist.html").read_text()


@app.get("/", response_class=HTMLResponse)
def index():
    return (Path(__file__).parent / "index.html").read_text()


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host=os.environ.get("HOST", "127.0.0.1"), port=int(os.environ.get("PORT", 8765)))
