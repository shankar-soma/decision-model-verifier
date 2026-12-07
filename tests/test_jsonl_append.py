"""Appending to a JSONL cache after an interrupted write (reliability audit M5)."""
import json
from pathlib import Path
import tempfile
import unittest

from verifier.data import open_append, read_jsonl


class AppendAfterInterruptedWrite(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.path = Path(self.dir.name) / "cache.jsonl"

    def tearDown(self):
        self.dir.cleanup()

    def append(self, row):
        with open_append(self.path) as stream:
            stream.write(json.dumps(row) + "\n")

    def test_cut_off_line_is_dropped_and_next_answer_kept(self):
        self.path.write_bytes(b'{"id": "a", "v": 1}\n{"id": "b", "v"')  # stopped mid-record
        self.append({"id": "c", "v": 3})
        self.assertEqual([r["id"] for r in read_jsonl(self.path)], ["a", "c"])

    def test_complete_record_without_newline_is_kept(self):
        self.path.write_bytes(b'{"id": "a", "v": 1}\n{"id": "b", "v": 2}')  # stopped before the newline
        self.append({"id": "c", "v": 3})
        self.assertEqual([r["id"] for r in read_jsonl(self.path)], ["a", "b", "c"])

    def test_cut_inside_a_character(self):
        self.path.write_bytes('{"id": "a", "t": "é"}\n{"id": "b", "t": "'.encode("utf-8") + "é".encode("utf-8")[:1])
        self.assertEqual([r["id"] for r in read_jsonl(self.path)], ["a"])  # reading does not fail
        self.append({"id": "c"})
        self.assertEqual([r["id"] for r in read_jsonl(self.path)], ["a", "c"])

    def test_single_cut_off_line(self):
        self.path.write_bytes(b'{"id": "a"')
        self.append({"id": "c"})
        self.assertEqual([r["id"] for r in read_jsonl(self.path)], ["c"])

    def test_clean_and_missing_files_are_untouched(self):
        self.append({"id": "a"})
        self.append({"id": "b"})
        self.assertEqual(self.path.read_text(encoding="utf-8"), '{"id": "a"}\n{"id": "b"}\n')


if __name__ == "__main__":
    unittest.main()
