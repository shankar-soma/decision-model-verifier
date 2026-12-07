"""Guards added after the reliability audit (H4, H9): they must refuse, not pass quietly."""
import argparse
import json
import tempfile
import unittest
from pathlib import Path

from verifier.reproduce import compare
from verifier.runner import Runner


class ReproduceGuards(unittest.TestCase):
    def check(self, published: dict, rebuilt: dict, released: bool = False) -> bool:
        with tempfile.TemporaryDirectory() as d:
            a, b = Path(d) / "published.json", Path(d) / "rebuilt.json"
            a.write_text(json.dumps(published))
            b.write_text(json.dumps(rebuilt))
            return compare(a, b, 1e-3, released)

    def test_match_passes(self):
        self.assertTrue(self.check({"f1": 0.5}, {"f1": 0.5004}))

    def test_difference_fails(self):
        self.assertFalse(self.check({"f1": 0.5}, {"f1": 0.6}))

    def test_missing_section_fails(self):
        self.assertFalse(self.check({"systems": {"f1": 0.5}}, {}))

    def test_nothing_compared_fails(self):
        self.assertFalse(self.check({}, {}))

    def test_released_entry_may_be_missing_only_without_judge_files(self):
        published = {"f1": 0.5, "comparisons": {"Ours minus released: gpt-4o-noscreen": 0.1}}
        self.assertTrue(self.check(published, {"f1": 0.5, "comparisons": {}}))
        self.assertFalse(self.check(published, {"f1": 0.5, "comparisons": {}}, released=True))


class MockGuard(unittest.TestCase):
    def test_real_run_refuses_a_folder_with_mock_answers(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)
            (out / "jev_responses.jsonl").write_text(json.dumps({"id": "x", "values": {}, "mock": True}) + "\n")
            args = argparse.Namespace(out=out, cleaned=None, llm_model="m", mock=False)
            with self.assertRaises(SystemExit):
                Runner(args)
            Runner(argparse.Namespace(out=out, cleaned=None, llm_model="m", mock=True))  # a mock run may reuse it


if __name__ == "__main__":
    unittest.main()
