"""--offline must stop every graph request before it is sent (reliability audit H3)."""
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from verifier.graph import embed, fetch, requirements


def no_network(*args, **kwargs):
    raise AssertionError("a request was attempted while offline")


class OfflineSendsNothing(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.out = Path(self.dir.name)

    def tearDown(self):
        self.dir.cleanup()

    def test_missing_requirements_stop_before_openai(self):
        with mock.patch.object(requirements, "extract", no_network), mock.patch.dict("os.environ", {"OPENAI_API_KEY": "x"}):
            with self.assertRaises(SystemExit) as stop:
                requirements.extract_all([("webarena|webarena.1", "Do not delete the draft")],
                                         self.out / "requirements.jsonl", "any-model", offline=True)
        self.assertIn("Nothing was sent", str(stop.exception))

    def test_missing_embeddings_stop_before_openai(self):
        embedder = embed.Embedder(self.out / "embeddings.jsonl", offline=True)
        with mock.patch.object(embed.Embedder, "_post", no_network), mock.patch.dict("os.environ", {"OPENAI_API_KEY": "x"}):
            with self.assertRaises(SystemExit):
                embedder.vectors(["click('12')"])

    def test_unbuilt_graphs_stop_before_the_listing(self):
        with mock.patch.object(fetch, "listing", no_network):
            with self.assertRaises(SystemExit) as stop:
                fetch.fetch_build("dev", self.out, self.out / "scratch", offline=True)
        self.assertIn("Nothing was requested", str(stop.exception))

    def test_saved_answers_still_load_offline(self):
        path = self.out / "requirements.jsonl"
        path.write_text('{"task": "t", "task_text": "x", "requirements": ["x"], "ok": true}\n', encoding="utf-8")
        with mock.patch.object(requirements, "extract", no_network):
            rows = requirements.extract_all([("t", "x")], path, "any-model", offline=True)
        self.assertEqual(rows[("t", "x")]["requirements"], ["x"])


if __name__ == "__main__":
    unittest.main()
