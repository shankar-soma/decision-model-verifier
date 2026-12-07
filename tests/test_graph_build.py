"""Graph build checks on real AgentRewardBench dev runs only (no hand-made fixtures).

Set ARB_CLEANED to the downloaded cleaned/ folder; the tests skip without it.
"""
import json
import os
from pathlib import Path
import unittest

from verifier.changes import build_changes
from verifier.data import find_files, official
from verifier.graph.build import build_graph, url_template
from verifier.trajectory import parse_trajectory

CLEANED = Path(os.environ.get("ARB_CLEANED", "")) if os.environ.get("ARB_CLEANED") else Path("missing-ARB_CLEANED")
# Real dev runs: a looping search run, a repeated-click run, a ServiceNow run.
RUNS = [("visualwebarena", "visualwebarena.64", "GenericAgent-gpt-4o-2024-11-20"),
        ("webarena", "webarena.666", "GenericAgent-meta-llama_Llama-3.3-70B-Instruct"),
        ("workarena", "workarena.servicenow.filter-three-items-uniform-expenses-and-find-total-return-large-l2",
         "GenericAgent-gpt-4o-2024-11-20")]


@unittest.skipUnless(CLEANED.exists(), "real trajectories not downloaded")
class GraphBuildOnRealRuns(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        files = find_files(CLEANED)
        dev = official("dev")
        cls.data = {}
        for key in RUNS:
            assert key in dev and key in files, key
            cls.data[key] = json.loads(files[key].read_text(encoding="utf-8"))

    def test_same_file_same_graph(self):
        for data in self.data.values():
            self.assertEqual(build_graph(data)["hash"], build_graph(data)["hash"])

    def test_levels_nest(self):
        """Same content (L0) implies same page (L1); same page implies same URL template (L2)."""
        for data in self.data.values():
            l1_of, l2_of = {}, {}
            for s in build_graph(data)["states"]:
                self.assertEqual(l1_of.setdefault(s["l0"], s["l1"]), s["l1"])
                self.assertEqual(l2_of.setdefault(s["l1"], s["l2"]), s["l2"])

    def test_edges_point_at_states(self):
        for data in self.data.values():
            graph = build_graph(data)
            for e in graph["edges"]:
                self.assertTrue(0 <= e["src"] < len(graph["states"]))
                self.assertTrue(e["dst"] is None or e["dst"] == e["src"] + 1)

    def test_commit_edges_are_the_reports_changes(self):
        for data in self.data.values():
            commits = {e["step"] for e in build_graph(data)["edges"] if e["kind"] == "commit"}
            changes = build_changes(data["steps"], parse_trajectory(data))
            self.assertEqual(commits, {s for c in changes for s in c["steps"]})

    def test_search_loop_stays_on_one_page(self):
        """visualwebarena.64 steps 5-13 retype the same boxes: one L1 page, several L0 contents."""
        graph = build_graph(self.data[RUNS[0]])
        states = [graph["states"][e["src"]] for e in graph["edges"] if 5 <= e["step"] <= 13]
        self.assertEqual(len({s["l1"] for s in states}), 1)
        self.assertGreater(len({s["l0"] for s in states}), 1)

    def test_servicenow_template_unwraps_wrapped_page(self):
        """ServiceNow pages are wrapped as .../params/target/<encoded page>; L2 must name the inner page."""
        urls = [s["url"] for s in build_graph(self.data[RUNS[2]])["states"] if "/params/target/" in s["url"]]
        self.assertTrue(urls)
        for url in urls:
            inner = url.split("/params/target/", 1)[1].split("%3F", 1)[0].split("?", 1)[0]
            self.assertTrue(url_template(url).split("/params/target/", 1)[1].startswith(inner), url)


if __name__ == "__main__":
    unittest.main()


@unittest.skipUnless(CLEANED.exists(), "real trajectories not downloaded")
class EvidenceLoopsRenderOnRealRuns(GraphBuildOnRealRuns):
    def test_search_loop_is_a_candidate(self):
        from verifier.graph.loops import candidates
        segments = candidates(build_graph(self.data[RUNS[0]]))["any"]
        self.assertTrue(any(a <= 7 and b >= 9 for a, b in segments), segments)

    def test_repeated_click_is_a_no_progress_repeat(self):
        from verifier.graph.loops import no_progress_repeats
        self.assertTrue(no_progress_repeats(build_graph(self.data[RUNS[1]])))

    def test_render_keeps_every_must_keep_item(self):
        from verifier.graph.evidence import across_visits, run_facts
        from verifier.graph.loops import candidates
        from verifier.graph.render import render
        for data in self.data.values():
            g = build_graph(data)
            r = render(g, across_visits(g), run_facts(g), candidates(g), budget_chars=20_000)
            self.assertEqual(r["survived"], r["must_keep"])
            self.assertEqual(render(g, across_visits(g), run_facts(g), candidates(g))["text"], render(g, across_visits(g), run_facts(g), candidates(g))["text"])
