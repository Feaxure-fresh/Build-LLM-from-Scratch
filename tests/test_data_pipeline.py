"""Offline checks for download limits, failures, and split leakage."""

import gzip
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from download_sample import BoundedReader, DownloadLimit, download
from prepare_data import prepare


class Response(io.BytesIO):
    headers = {}

    def geturl(self):
        return "https://example.test/fixture.json.gz"


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory(dir=ROOT)
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)

    def fake_download(self, payload, **limits):
        with patch("urllib.request.urlopen", return_value=Response(payload)):
            return download("https://example.test/fixture.json.gz", self.root / "raw.jsonl", **limits)

    def test_stops_at_document_limit_and_keeps_metadata(self):
        rows = [{"id": str(i), "text": "hello world", "metadata": {"url": "example"}}
                for i in range(20)]
        payload = gzip.compress("".join(json.dumps(r) + "\n" for r in rows).encode())
        report = self.fake_download(payload, max_docs=3)
        saved = [json.loads(line) for line in (self.root / "raw.jsonl").read_text().splitlines()]
        self.assertEqual(saved, rows[:3])
        self.assertEqual(report["stop_reason"], "document_limit")
        self.assertLessEqual(report["compressed_bytes_read"], 8 * 2**20)

    def test_bounded_reader_never_reads_beyond_budget(self):
        response = Response(b"x" * 1000)
        reader = BoundedReader(response, 13)
        self.assertEqual(len(reader.read(1000)), 13)
        with self.assertRaises(DownloadLimit):
            reader.read(1)
        self.assertEqual(response.tell(), 13)

    def test_output_limit_only_saves_complete_records(self):
        line = json.dumps({"text": "hello"}) + "\n"
        report = self.fake_download(gzip.compress((line * 10).encode()),
                                    max_output_bytes=len(line.encode()) + 1)
        self.assertEqual(report["documents"], 1)
        self.assertEqual(report["stop_reason"], "output_byte_limit")
        self.assertEqual((self.root / "raw.jsonl").read_text(), line)

    def test_oversized_record_does_not_publish_empty_output(self):
        with self.assertRaises(ValueError):
            self.fake_download(gzip.compress(b'{"text":"' + b"x" * 10000 + b'"}\n'),
                               max_line_bytes=100)
        self.assertFalse((self.root / "raw.jsonl").exists())
        self.assertFalse((self.root / "raw.jsonl.part").exists())

    def test_corrupt_gzip_does_not_publish_output(self):
        with self.assertRaises(gzip.BadGzipFile):
            self.fake_download(b"not gzip")
        self.assertFalse((self.root / "raw.jsonl").exists())
        self.assertFalse((self.root / "raw.jsonl.part").exists())

    def test_dedup_before_split_and_reproducibility(self):
        rows = [{"id": "a", "text": "hello   world"},
                {"id": "duplicate", "text": "hello world"},
                {"id": "b", "text": "another document"},
                {"id": "short", "text": "x"}]
        raw = self.root / "raw.jsonl"
        raw.write_text("".join(json.dumps(r) + "\n" for r in rows))
        for run in ("one", "two"):
            report = prepare(raw, self.root / run, self.root / f"{run}.json", min_chars=5)
            self.assertEqual(report["filter_counts"]["exact_duplicates"], 1)
            self.assertEqual(report["filter_counts"]["too_short"], 1)
            self.assertEqual(report["retained_documents"], 2)
        for split in ("train", "validation"):
            self.assertEqual((self.root / "one" / f"{split}.jsonl").read_bytes(),
                             (self.root / "two" / f"{split}.jsonl").read_bytes())
        train = json.loads((self.root / "one/train.jsonl").read_text())
        validation = json.loads((self.root / "one/validation.jsonl").read_text())
        self.assertNotEqual(train["text_sha256"], validation["text_sha256"])


if __name__ == "__main__":
    unittest.main()
