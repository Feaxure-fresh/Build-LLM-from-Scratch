#!/usr/bin/env python3
"""Stream a bounded prefix of one official Dolma web-text shard (no dependencies)."""

import argparse
from datetime import datetime, timezone
import gzip
import hashlib
import json
from pathlib import Path
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
SOURCE = "https://olmo-data.org/dolma-v1_7/c4-filtered/c4-0000.json.gz"
CARD = "https://huggingface.co/datasets/allenai/dolma"


class DownloadLimit(Exception):
    """The compressed response has reached the configured byte budget."""


class BoundedReader:
    """Limit bytes consumed from HTTP, even when the server ignores Range headers."""

    def __init__(self, response, limit):
        self.response = response
        self.limit = limit
        self.count = 0

    def read(self, size=-1):
        remaining = self.limit - self.count
        if remaining <= 0:
            raise DownloadLimit
        data = self.response.read(min(remaining, size if size >= 0 else remaining))
        self.count += len(data)
        return data


def download(url, output, max_docs=100, max_download_bytes=8 * 2**20,
             max_output_bytes=2 * 2**20, max_line_bytes=2**20):
    """Save only complete JSON records; publish nothing on network/format errors.

    Byte limits apply to response payload read by Python and serialized JSONL.
    Network/TLS buffers can receive additional bytes before the connection closes.
    The gzip trailer is not verified when intentionally stopping before EOF.
    """
    if min(max_docs, max_download_bytes, max_output_bytes, max_line_bytes) <= 0:
        raise ValueError("All limits must be positive")
    output = Path(output)
    if output.exists():
        raise FileExistsError(f"Already exists: {output}; remove it explicitly to re-download")
    output.parent.mkdir(parents=True, exist_ok=True)
    partial = output.with_suffix(output.suffix + ".part")
    count = saved = 0
    digest = hashlib.sha256()
    reason = "end_of_shard"
    request = urllib.request.Request(url, headers={
        "User-Agent": "GPT_600-learning/1.0", "Accept-Encoding": "identity",
    })
    try:
        with urllib.request.urlopen(request, timeout=30) as response, partial.open("wb") as dest:
            stream = BoundedReader(response, max_download_bytes)
            final_url = response.geturl()
            etag = response.headers.get("ETag")
            with gzip.GzipFile(fileobj=stream, mode="rb") as uncompressed:
                while count < max_docs:
                    try:
                        line = uncompressed.readline(max_line_bytes + 1)
                    except DownloadLimit:
                        reason = "compressed_byte_limit"
                        break
                    if not line:
                        break
                    if len(line) > max_line_bytes:
                        reason = "record_byte_limit"
                        break
                    record = json.loads(line)
                    if not isinstance(record, dict) or not isinstance(record.get("text"), str):
                        raise ValueError("Expected a Dolma JSON object with a string 'text' field")
                    encoded = (json.dumps(record, ensure_ascii=False) + "\n").encode("utf-8")
                    if saved + len(encoded) > max_output_bytes:
                        reason = "output_byte_limit"
                        break
                    dest.write(encoded)
                    digest.update(encoded)
                    saved += len(encoded)
                    count += 1
                else:
                    reason = "document_limit"
        if count == 0:
            raise ValueError(f"No complete documents saved ({reason}); increase a limit")
        partial.replace(output)
    finally:
        partial.unlink(missing_ok=True)
    report = {
        "dataset": "allenai/dolma", "version": "v1_7", "subset": "c4-filtered",
        "dataset_card": CARD, "dataset_license": "ODC-BY (see dataset card/source terms)",
        "source_url": url, "resolved_url": final_url, "etag": etag,
        "retrieved_at_utc": datetime.now(timezone.utc).isoformat(),
        "sampling": "first complete records from one shard; not a random/representative sample",
        "documents": count, "compressed_bytes_read": stream.count,
        "output_bytes": saved, "sha256": digest.hexdigest(), "stop_reason": reason,
        "limits": {"documents": max_docs, "compressed_bytes": max_download_bytes,
                   "output_bytes": max_output_bytes, "record_bytes": max_line_bytes},
    }
    output.with_suffix(".manifest.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def positive_int(value):
    """An argparse integer that cannot silently disable a limit."""
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("must be positive")
    return number


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-docs", type=positive_int, default=100)
    parser.add_argument("--max-download-bytes", type=positive_int, default=8 * 2**20)
    parser.add_argument("--max-output-bytes", type=positive_int, default=2 * 2**20)
    parser.add_argument("--max-line-bytes", type=positive_int, default=2**20)
    args = parser.parse_args()
    report = download(SOURCE, ROOT / "data/raw/dolma_c4_sample.jsonl", **vars(args))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
