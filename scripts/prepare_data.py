#!/usr/bin/env python3
"""Clean, exact-deduplicate, and split the tiny downloaded corpus before tokenization."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import unicodedata

ROOT = Path(__file__).resolve().parents[1]


def normalize(text):
    """Normalize Unicode and whitespace, preserving paragraph boundaries."""
    text = unicodedata.normalize("NFC", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    return "\n".join(" ".join(line.split()) for line in text.split("\n")).strip()


def prepare(input_path, output_dir, report_path, min_chars=100, val_fraction=0.1, seed=42):
    """Deduplicate before seeded splitting, retaining original document metadata."""
    if min_chars < 1 or not 0 < val_fraction < 1:
        raise ValueError("min_chars must be positive and val_fraction must be between 0 and 1")
    output_dir, report_path = Path(output_dir), Path(report_path)
    targets = [output_dir / f"{split}.jsonl" for split in ("train", "validation")]
    if any(path.exists() for path in [*targets, report_path]):
        raise FileExistsError("Processed output/report already exists; remove it explicitly to rerun")
    counts, seen, records = Counter(), set(), []
    with Path(input_path).open(encoding="utf-8") as source:
        for line in source:
            counts["input_documents"] += 1
            record = json.loads(line)
            text = normalize(record["text"])
            if len(text) < min_chars:
                counts["too_short"] += 1
                continue
            checksum = hashlib.sha256(text.encode("utf-8")).hexdigest()
            if checksum in seen:
                counts["exact_duplicates"] += 1
                continue
            seen.add(checksum)
            records.append({**record, "text": text, "text_sha256": checksum})
    if len(records) < 2:
        raise ValueError("Need at least two unique eligible documents for train/validation")
    random.Random(seed).shuffle(records)
    val_count = max(1, min(len(records) - 1, round(len(records) * val_fraction)))
    partitions = {"train": records[val_count:], "validation": records[:val_count]}
    output_dir.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    summaries = {}
    for split, docs in partitions.items():
        payload = "".join(json.dumps(doc, ensure_ascii=False) + "\n" for doc in docs).encode("utf-8")
        (output_dir / f"{split}.jsonl").write_bytes(payload)
        summaries[split] = {"documents": len(docs), "characters": sum(len(d["text"]) for d in docs),
                            "bytes": len(payload), "sha256": hashlib.sha256(payload).hexdigest()}
    report = {
        "input_sha256": hashlib.sha256(Path(input_path).read_bytes()).hexdigest(),
        "filter_counts": dict(counts), "retained_documents": len(records),
        "seed": seed, "validation_fraction": val_fraction, "min_chars": min_chars,
        "splits": summaries,
        "scope": "Learning only: length filter and exact dedup; no fuzzy dedup, language/quality "
                 "classification, PII filtering, or benchmark decontamination. Counts are not tokens.",
    }
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--min-chars", type=int, default=100)
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    report = prepare(ROOT / "data/raw/dolma_c4_sample.jsonl", ROOT / "data/processed",
                     ROOT / "results/preparation_report.json", **vars(args))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
