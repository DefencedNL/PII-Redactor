"""Build a training dataset from this app's own usage and fine-tune GLiNER2 on it.

Two sources feed the dataset (training_data.jsonl, one gliner2 training record per line):
 - manual examples entered on the Trainer page
 - false-positive corrections flagged in the main page's entity table

Training itself runs in a background thread, serialized with live redaction via the
same GPU lock, using https://github.com/fastino-ai/GLiNER2#-training-custom-models.
That library (gliner2[train] extra) is imported lazily so the app still starts without it.
"""
import json
import random
import threading
import time
import uuid
from pathlib import Path

MIN_EXAMPLES = 5


def _read_examples(path):
    path = Path(path)
    if not path.exists():
        return []
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            out.append(json.loads(line))
    return out


def _write_examples(path, examples):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    body = "\n".join(json.dumps(e, ensure_ascii=False) for e in examples)
    path.write_text(body + ("\n" if body else ""), encoding="utf-8")


def list_examples(path):
    examples = _read_examples(path)
    counts = {}
    for e in examples:
        for label, mentions in e.get("output", {}).get("entities", {}).items():
            counts[label] = counts.get(label, 0) + len(mentions)
    return {
        "count": len(examples),
        "label_counts": counts,
        "examples": [{"input": e["input"], "entities": e.get("output", {}).get("entities", {})} for e in examples],
    }


def add_example(path, text, entities):
    """entities: {label: [mention, ...]}. Each mention must be a case-insensitive substring
    of text (gliner2's training format matches mentions against the input that way)."""
    text = text.strip()
    if not text:
        raise ValueError("Text can't be empty")
    cleaned = {}
    for label, mentions in entities.items():
        label = label.strip()
        mentions = [m.strip() for m in mentions if m and m.strip()]
        if label and mentions:
            cleaned[label] = mentions
    if not cleaned:
        raise ValueError("Add at least one labeled entity")
    low = text.lower()
    for label, mentions in cleaned.items():
        for m in mentions:
            if m.lower() not in low:
                raise ValueError(f'"{m}" does not appear in the text (case-insensitive)')
    examples = _read_examples(path)
    examples.append({"input": text, "output": {"entities": cleaned}})
    _write_examples(path, examples)
    return len(examples)


FALSE_POSITIVE_WINDOW = 200  # chars kept on each side of a flagged span, snapped to word boundaries


def _crop_window(text, start, end, radius=FALSE_POSITIVE_WINDOW):
    lo, hi = max(0, start - radius), min(len(text), end + radius)
    while lo > 0 and not text[lo - 1].isspace():
        lo -= 1
    while hi < len(text) and not text[hi].isspace():
        hi += 1
    return lo, hi


def add_false_positive(path, text, entities, index):
    """entities: the full span list /api/redact returned for `text` (start, end, label, text).

    Builds a corrected record from a small window of text around the flagged span (its
    surrounding sentence or so), not the whole document: for the flagged span's label, the
    true entities are every *other* span of that label inside that same window (what the
    reviewer implicitly left standing by only flagging this one). Cropping to a window keeps
    that "left standing" assumption honest -- in a long document with many mentions of the
    same label, asserting all of them correct off the back of one flagged mistake would bake
    in anything else wrong nearby that the reviewer didn't actually look at.
    """
    if not (0 <= index < len(entities)):
        raise ValueError("Unknown entity index")
    flagged = entities[index]
    label = flagged["label"]
    if text[flagged["start"]:flagged["end"]] != flagged["text"]:
        raise ValueError("Entity span does not match the given text")
    lo, hi = _crop_window(text, flagged["start"], flagged["end"])
    kept = [{"text": e["text"], "start": e["start"] - lo, "end": e["end"] - lo}
            for i, e in enumerate(entities)
            if i != index and e["label"] == label and lo <= e["start"] and e["end"] <= hi]
    examples = _read_examples(path)
    examples.append({"input": text[lo:hi], "output": {"entities": {label: kept}}})
    _write_examples(path, examples)
    return len(examples)


def delete_example(path, index):
    examples = _read_examples(path)
    if not (0 <= index < len(examples)):
        raise ValueError("Unknown example index")
    examples.pop(index)
    _write_examples(path, examples)
    return len(examples)


# ---- background training job: one at a time, polled by id ----

_job = None
_job_lock = threading.Lock()


def job_status():
    return dict(_job) if _job else None


def start(data_path, models_dir, model_id, device, gpu_lock, num_epochs=10, batch_size=8):
    global _job
    with _job_lock:
        if _job and _job["status"] in ("queued", "running"):
            raise RuntimeError("A training job is already running")
        examples = _read_examples(data_path)
        if len(examples) < MIN_EXAMPLES:
            raise RuntimeError(f"Need at least {MIN_EXAMPLES} training examples (have {len(examples)})")
        jid = uuid.uuid4().hex[:8]
        _job = {"id": jid, "status": "queued", "created": time.time(), "total_examples": len(examples),
                "error": None, "output_dir": None}
    threading.Thread(
        target=_run, args=(examples, Path(models_dir), model_id, device, gpu_lock, num_epochs, batch_size),
        daemon=True,
    ).start()
    return jid


def _run(examples, models_dir, model_id, device, gpu_lock, num_epochs, batch_size):
    job = _job
    job["status"] = "running"
    out_dir = models_dir / time.strftime("%Y%m%d_%H%M%S")
    try:
        examples = list(examples)
        random.Random(42).shuffle(examples)
        # a small dataset isn't worth splitting: train on all of it, skip held-out eval
        has_eval = len(examples) >= 10
        split = int(len(examples) * 0.85) if has_eval else len(examples)
        train_examples, val_examples = examples[:split], examples[split:]

        out_dir.mkdir(parents=True, exist_ok=True)
        train_path = out_dir / "train.jsonl"
        _write_examples(train_path, train_examples)
        val_path = None
        if val_examples:
            val_path = out_dir / "val.jsonl"
            _write_examples(val_path, val_examples)

        with gpu_lock:
            try:
                from gliner2 import AutoExtractor
                from gliner2.training.trainer import ExtractorTrainer, TrainingConfig
            except ImportError as e:
                raise RuntimeError(
                    "Training support isn't installed (pip install 'gliner2[train]', "
                    "or rebuild the Docker image after adding it to requirements.txt)"
                ) from e

            base_model = AutoExtractor.from_pretrained(model_id, map_location=device)
            config = TrainingConfig(
                output_dir=str(out_dir), num_epochs=num_epochs, batch_size=batch_size,
                encoder_lr=1e-5, task_lr=5e-4,
                eval_strategy="steps" if val_path else "no", save_best=bool(val_path),
            )
            run = ExtractorTrainer(base_model, config)
            run.train(train_data=str(train_path), eval_data=str(val_path) if val_path else None)
            del base_model, run
            if device.startswith("cuda"):
                import torch
                torch.cuda.empty_cache()

        best = out_dir / "best"
        job["output_dir"] = str(best if best.exists() else out_dir)
        job["status"] = "done"
    except Exception as e:
        job["status"], job["error"] = "error", str(e)
