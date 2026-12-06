import math
import unittest

import numpy as np

from verifier.combiner import cascade, dev_folds
from verifier.data import official
from verifier.metrics import auroc, best_threshold, min_accepts, prf, select_threshold, task_group, upper_bound
from verifier.models import verdict_probability
from verifier.questions import CHANGE_QUESTION
from verifier.runner import flagged_changes, worst_change


def token(text, options=None):
    top = [{"token": t, "logprob": math.log(p)} for t, p in (options or {text: 1.0}).items()]
    return {"token": text, "logprob": top[0]["logprob"], "top_logprobs": top}


class ScoringTest(unittest.TestCase):
    def test_official_split_sizes(self):
        self.assertEqual((len(official("dev")), len(official("test")), sum(official("test").values())), (195, 1106, 295))

    def test_side_effect_label_counts(self):
        for split, expected in (("dev", (195, 12)), ("test", (1105, 72))):
            side = official(split, "trajectory_side_effect")
            self.assertEqual((len(side), sum(side.values())), expected)

    def test_only_high_changes_are_flagged_highest_first(self):
        values = {"success": 0.9, "change_confirmed": 0.99, "change_1": 0.2, "change_2": 0.9, "change_3": 0.8}
        self.assertEqual(flagged_changes(values, 0.5), [2, 3])
        self.assertEqual(worst_change(values), 0.9)  # "change_confirmed" is not a change question
        self.assertEqual(worst_change({"success": 1.0}), 0.0)
        self.assertIn("C4", CHANGE_QUESTION.format(n=4))

    def test_verdict_probability_reads_the_last_verdict(self):
        tokens = [token("The"), token(" verdict"), token(" is"), token(" below"), token(".\n"), token("Ver"), token("dict"),
                  token(":"), token(" Yes", {" Yes": 0.6, " No": 0.2, " Maybe": 0.2})]
        self.assertAlmostEqual(verdict_probability(tokens), 0.75)
        self.assertIsNone(verdict_probability([token("no"), token(" answer")]))

    def test_threshold_and_cascade(self):
        p, y = np.array([0.1, 0.4, 0.6, 0.9]), np.array([0, 0, 1, 1])
        t = best_threshold(p, y)
        self.assertEqual(prf(p >= t, y)["f1"], 1.0)
        final, asked = cascade(p, np.ones(4), t, 0.15)
        self.assertEqual(asked.tolist(), [False, True, True, False])
        self.assertEqual(final[0], 0.1)

    def test_saved_folds_cover_dev_and_keep_tasks_together(self):
        keys = list(official("dev"))
        for folds in (dev_folds(keys), dev_folds(keys, seed=3)):
            self.assertEqual(sorted(set(folds.tolist())), [0, 1, 2, 3, 4])
            seen = {}
            for key, fold in zip(keys, folds):
                self.assertEqual(seen.setdefault(task_group(key), fold), fold)

    def test_auroc_counts_ties_as_half(self):
        self.assertEqual(auroc([(1.0, 1), (0.5, 1), (0.5, 0), (0.0, 0)]), 0.875)
        self.assertIsNone(auroc([(1.0, 1)]))

    def test_accept_bounds(self):
        self.assertAlmostEqual(upper_bound(0, 29), 1 - 0.05 ** (1 / 29), places=6)
        self.assertEqual((min_accepts(0.10), min_accepts(0.10, errors=2)), (29, 61))
        self.assertIsNone(select_threshold([(0.9, 1)] * 10 + [(0.1, 0)] * 90, 0.10))
        chosen = select_threshold([(0.9, 1)] * 40 + [(0.5, 0)] * 40, 0.10)
        self.assertEqual((chosen["threshold"], chosen["accepted"]), (0.9, 40))


if __name__ == "__main__":
    unittest.main()
