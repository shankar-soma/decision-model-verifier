import unittest

from verifier.trajectory import loop_features, parse_trajectory


def make(trees_and_urls, actions):
    steps = []
    for i, ((url, tree), action) in enumerate(zip(trees_and_urls, actions)):
        steps.append({"num": i, "action": action, "url": url, "axtree": tree})
    return {"goal": "g", "steps": steps}


class LoopFeaturesTest(unittest.TestCase):
    def test_revisit_and_repeated_actions(self):
        a, b = ("/a", "[1] button 'Go'"), ("/b", "[2] button 'Back'")
        data = make([a, b, a, b, a, b, b],
                    ["click('1')", "click('2')"] * 3 + [None])
        feats = loop_features(data["steps"], parse_trajectory(data))
        self.assertEqual(feats["distinct_states"], 2)
        self.assertEqual(feats["revisits"], 4)
        self.assertEqual(feats["max_state_visits"], 4)
        self.assertEqual(feats["repeated_ngrams"], 2)

    def test_distinct_pages_have_no_repetition(self):
        pages = [(f"/p{i}", f"[1] button 'B{i}'") for i in range(4)]
        data = make(pages, ["click('1')"] * 3 + [None])
        feats = loop_features(data["steps"], parse_trajectory(data))
        self.assertEqual(feats["revisits"], 0)

    def test_element_ids_do_not_break_state_equality(self):
        data = make([("/a", "[10] button 'Go'"), ("/b", "[11] link 'X'"), ("/a", "[99] button 'Go'")],
                    ["click('10')", "click('11')", None])
        self.assertEqual(loop_features(data["steps"], parse_trajectory(data))["revisits"], 1)


if __name__ == "__main__":
    unittest.main()
