"""Bulk redaction: collect files (incl. from zips), process them in a background job, zip the result."""
import csv
import io
import json
import os
import shutil
import tempfile
import threading
import time
import uuid
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import PurePosixPath

from .textfile import sniff

DOCUMENT_TYPES = {".docx", ".pdf", ".xlsx", ".xlsm"}  # everything else is accepted when its content reads as text
MAX_FILES = 1000
MAX_FILE_BYTES = 100 * 1024 * 1024
MAX_TOTAL_BYTES = 1024 * 1024 * 1024  # uncompressed, guards against zip bombs
JOB_TTL_SECONDS = 2 * 3600

_jobs = {}
_lock = threading.Lock()
_worker = ThreadPoolExecutor(max_workers=1)  # one job at a time; the model is the bottleneck anyway


def _clean_path(name):
    """Safe relative path inside the output zip, or None to skip (dirs, hidden files, macOS junk)."""
    p = PurePosixPath(name.replace("\\", "/"))
    parts = [x for x in p.parts if x not in ("", "/", ".")]
    if not parts or ".." in parts:
        return None
    if any(x.startswith(".") or x == "__MACOSX" for x in parts):
        return None
    return "/".join(parts)


def collect(uploads):
    """uploads: [(filename, bytes)] -> (entries [(relpath, bytes)], skipped [(name, reason)]).

    Zips are unpacked (one level); their folder structure is kept.
    """
    entries, skipped, total = [], [], 0

    def add(path, data):
        nonlocal total
        ext = os.path.splitext(path)[1].lower()
        if ext not in DOCUMENT_TYPES and sniff(data) is None:
            skipped.append((path, f"binary file{f' ({ext})' if ext else ''}, not readable as text"))
            return
        if len(entries) >= MAX_FILES:
            skipped.append((path, f"over the {MAX_FILES} file limit"))
            return
        total += len(data)
        if total > MAX_TOTAL_BYTES:
            raise ValueError("upload is larger than 1 GB uncompressed")
        # same name twice (e.g. two uploads called report.pdf): keep both
        base, n, final = path, 2, path
        while any(e[0] == final for e in entries):
            stem, ext2 = os.path.splitext(base)
            final, n = f"{stem} ({n}){ext2}", n + 1
        entries.append((final, data))

    for name, data in uploads:
        if name.lower().endswith(".zip"):
            try:
                zf = zipfile.ZipFile(io.BytesIO(data))
            except zipfile.BadZipFile:
                skipped.append((name, "not a valid zip"))
                continue
            zip_root = os.path.splitext(os.path.basename(name))[0] if len(uploads) > 1 else ""
            for info in zf.infolist():
                if info.is_dir():
                    continue
                path = _clean_path(info.filename)
                if path is None:
                    if ".." in info.filename.replace("\\", "/").split("/"):
                        skipped.append((info.filename, "unsafe path"))
                    continue
                if zip_root:
                    path = f"{zip_root}/{path}"
                if path.lower().endswith(".zip"):
                    skipped.append((path, "nested zips are not unpacked"))
                    continue
                if info.flag_bits & 0x1:
                    skipped.append((path, "encrypted in zip"))
                    continue
                if info.file_size > MAX_FILE_BYTES:
                    skipped.append((path, "larger than 100 MB"))
                    continue
                add(path, zf.read(info))
        else:
            path = _clean_path(os.path.basename(name))
            if path is None:
                continue
            if len(data) > MAX_FILE_BYTES:
                skipped.append((path, "larger than 100 MB"))
                continue
            add(path, data)
    return entries, skipped


def _expire():
    now = time.time()
    with _lock:
        for jid in [j for j, job in _jobs.items() if now - job["created"] > JOB_TTL_SECONDS and job["status"] in ("done", "error")]:
            shutil.rmtree(_jobs.pop(jid)["dir"], ignore_errors=True)


def start(entries, skipped, process, new_builder):
    """process(relpath, data, builder) -> (output bytes, redaction count, warning). Returns the job id."""
    _expire()
    jid = uuid.uuid4().hex
    job = {"id": jid, "status": "queued", "created": time.time(), "total": len(entries), "done": 0,
           "current": None, "results": [{"file": p, "status": "skipped", "redactions": 0, "message": r} for p, r in skipped],
           "dir": tempfile.mkdtemp(prefix="pii-bulk-"), "error": None, "unique": 0}
    with _lock:
        _jobs[jid] = job
    _worker.submit(_run, job, entries, process, new_builder())
    return jid


def _run(job, entries, process, builder):
    job["status"] = "running"
    out_path = os.path.join(job["dir"], "redacted.zip")
    try:
        with zipfile.ZipFile(out_path, "w", zipfile.ZIP_DEFLATED) as zf:
            for path, data in entries:
                job["current"] = path
                try:
                    out, n, warning = process(path, data, builder)
                    zf.writestr(f"redacted/{path}", out)
                    job["results"].append({"file": path, "status": "warning" if warning else "ok",
                                           "redactions": n, "message": warning})
                except Exception as e:
                    job["results"].append({"file": path, "status": "error", "redactions": 0, "message": str(e)[:300]})
                job["done"] += 1
                job["unique"] = len(builder.mapping)
            rows = builder.rows(with_files=True)
            zf.writestr("mapping.json", json.dumps(rows, indent=2, ensure_ascii=False))
            buf = io.StringIO()
            w = csv.writer(buf)
            w.writerow(["tag", "placeholder", "value", "variants", "count", "files"])
            for r in rows:
                w.writerow([r["label"], r["placeholder"], r["value"], " / ".join(r["variants"]), r["count"], " | ".join(r["files"])])
            zf.writestr("mapping.csv", "﻿" + buf.getvalue())  # BOM so Excel reads UTF-8
            buf = io.StringIO()
            w = csv.writer(buf)
            w.writerow(["file", "status", "redactions", "message"])
            for r in sorted(job["results"], key=lambda r: r["file"]):
                w.writerow([r["file"], r["status"], r["redactions"], r["message"]])
            zf.writestr("report.csv", "﻿" + buf.getvalue())
        job["zip"] = out_path
        job["status"] = "done"
    except Exception as e:
        job["status"], job["error"] = "error", str(e)
    finally:
        job["current"] = None


def status(jid):
    job = _jobs.get(jid)
    if not job:
        return None
    return {k: job[k] for k in ("id", "status", "total", "done", "current", "results", "error", "unique")}


def zip_path(jid):
    job = _jobs.get(jid)
    return job.get("zip") if job and job["status"] == "done" else None
