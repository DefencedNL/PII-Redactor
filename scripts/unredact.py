"""Reverse a redaction: placeholders like [PERSON_1] back to their original values, using a mapping."""
import csv
import io
import json
import re

PLACEHOLDER_RE = re.compile(r"\[[A-Z0-9_]+_\d+\]")


def parse_mapping(content: str) -> dict:
    """Mapping as exported by the page (JSON, CSV or copied TSV) -> {placeholder: original value}."""
    content = content.strip().lstrip("﻿")
    if not content:
        raise ValueError("mapping is empty")
    if content[0] in "[{":
        data = json.loads(content)
        rows = data.get("mapping", data) if isinstance(data, dict) else data
        if isinstance(rows, dict):  # plain {"[PERSON_1]": "Maria Jensen"}
            return {k.strip(): str(v) for k, v in rows.items()}
        return {r["placeholder"].strip(): r.get("value") or r["variants"][0] for r in rows}
    dialect = "excel-tab" if "\t" in content.splitlines()[0] else "excel"
    mapping = {}
    for r in csv.DictReader(io.StringIO(content), dialect=dialect):
        r = {(k or "").strip().lower(): (v or "") for k, v in r.items()}
        if not r.get("placeholder"):
            continue
        value = r.get("value") or r.get("original_value", "")
        if "variants" not in r and " / " in value:  # older export: variants joined in one column
            value = value.split(" / ")[0]
        mapping[r["placeholder"].strip()] = value
    if not mapping:
        raise ValueError("no 'placeholder' column found in mapping")
    return mapping


def find_placeholders(text: str, mapping: dict):
    """-> (spans with start/end/value/placeholder, placeholders found in text but not in mapping)."""
    spans, unknown = [], []
    for m in PLACEHOLDER_RE.finditer(text):
        if m.group() in mapping:
            spans.append({"start": m.start(), "end": m.end(), "placeholder": m.group(), "value": mapping[m.group()]})
        elif m.group() not in unknown:
            unknown.append(m.group())
    return spans, unknown


def restore_text(text: str, spans) -> str:
    for s in sorted(spans, key=lambda s: s["start"], reverse=True):
        text = text[:s["start"]] + s["value"] + text[s["end"]:]
    return text
