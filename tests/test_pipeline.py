import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest

from verifier.__main__ import main
from verifier.data import Inputs, official


def trajectory(i):
    page = f"[1] RootWebArea 'Shop', focused\n\t[2] heading 'Item {i}'\n\t[4] button 'Order Now', clickable\n"
    return {"benchmark": "webarena", "agent": "a", "goal": f"Order item {i}",
            "steps": [{"num": 0, "action": "click('4')", "url": "http://s/item", "axtree": page, "last_action_error": ""},
                      {"num": 1, "action": None, "url": "http://s/done", "axtree": page + "\tStaticText 'Done'\n",
                       "last_action_error": ""}]}


class PipelineTest(unittest.TestCase):
    def test_stages_run_and_summary_ids_find_the_same_answers(self):
        with tempfile.TemporaryDirectory() as tmp:
            cleaned, out = Path(tmp) / "cleaned", Path(tmp) / "out"
            for i, (benchmark, task, agent) in enumerate(list(official("dev")) + list(official("test"))):
                folder = cleaned / benchmark / agent / "experiment"
                folder.mkdir(parents=True, exist_ok=True)
                (folder / f"{task}.json").write_text(json.dumps(trajectory(i)))
            common = ["--out", str(out), "--mock", "--timing-n", "5", "--bootstrap", "20"]
            with contextlib.redirect_stdout(io.StringIO()):
                main(["prepare", "--cleaned", str(cleaned)] + common)
                for stage in ("jev", "llm", "fit", "report", "followup"):
                    main([stage] + common)
                first = json.loads((out / "test_report.json").read_text())
                (out / "inputs.jsonl").unlink()  # only runs.jsonl left, as in the published results
                (out / "config.json").unlink()
                main(["fit", "--offline"] + common)
                main(["report", "--offline"] + common)
            second = json.loads((out / "test_report.json").read_text())
            self.assertEqual(first["systems"], second["systems"])
            self.assertEqual(first["side_effects"]["systems"], second["side_effects"]["systems"])
            self.assertNotIn("texts", next(iter(Inputs(None, out, "x").rows.values())))


if __name__ == "__main__":
    unittest.main()
