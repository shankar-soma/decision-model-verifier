import unittest

from verifier.records import INPUT_ARMS, prepare, render


def page(*lines):
    return "[1] RootWebArea 'Shop', focused\n" + "".join(f"\t{line}\n" for line in lines)


def run(steps, goal="Order one laptop"):
    return prepare({"benchmark": "webarena", "agent": "a", "goal": goal,
                    "steps": [{"num": i, "action": a, "url": u, "axtree": t, "screenshot_path": "s.png", "last_action_error": ""}
                              for i, (a, u, t) in enumerate(steps)]})


FORM = page("[2] heading 'Laptop'", "[3] combobox 'Quantity' value='1', clickable", "[4] button 'Order Now', clickable")
FORM5 = FORM.replace("value='1'", "value='5'")


def done(number):
    return page("[8] heading 'Order Status'", f"StaticText 'Request Number: {number}'", "[9] link 'Back', clickable")


class TransitionTests(unittest.TestCase):
    def test_duplicate_order_is_two_entries_with_outcome_and_inputs(self):
        prepared = run([("select_option('3', '5')", "http://s/item", FORM), ("click('4')", "http://s/item", FORM5),
                        ("click('9')", "http://s/done1", done("REQ1")), ("click('4')", "http://s/item", FORM),
                        (None, "http://s/done2", done("REQ2"))])
        first, second = prepared["changes"]
        self.assertEqual(list(first["entered"].values()), ["5"])
        self.assertEqual(second["entered"], {})
        self.assertEqual(second["same_as"], 1)
        self.assertEqual(first["page"], "Laptop")
        self.assertIn("Request Number: REQ2", second["appeared"])
        text = render(prepared, "record")
        self.assertIn("C2 | step 3 | click button 'Order Now'", text)
        self.assertIn("same action on the same page as C1", text)
        self.assertNotIn("confirmed", text)

    def test_vote_without_new_url_is_listed_with_its_place(self):
        before = page("[2] heading 'A post'", "[5] heading 'Ann wrote'", "[6] button 'Downvote', clickable", "StaticText '10'")
        after = before.replace("StaticText '10'", "StaticText '9'")
        (entry,) = run([("click('6')", "http://s/p", before), (None, "http://s/p", after)])["changes"]
        self.assertEqual((entry["page"], entry["near"]), ("A post", "Ann wrote"))
        self.assertEqual((entry["appeared"], entry["disappeared"]), (["9"], ["10"]))

    def test_moving_around_is_not_a_change(self):
        a = page("[2] button 'Search', clickable", "[3] link 'Submit', clickable", "[4] button 'Close', clickable")
        prepared = run([("click('2')", "http://s/a", a), ("click('3')", "http://s/b", a), ("click('4')", "http://s/c", a),
                        (None, "http://s/d", a)])
        self.assertEqual(prepared["changes"], [])
        self.assertIn("(none detected)", render(prepared, "record"))

    def test_silent_submit_counts_and_identical_repeats_collapse(self):
        form = page("[2] button 'Submit', clickable")
        (entry,) = run([("click('2')", "http://s/f", form)] * 3 + [(None, "http://s/f", form)])["changes"]
        self.assertEqual((entry["steps"], entry["visible"]), ([0, 1, 2], False))

    def test_record_arm_shows_the_page_after_a_change(self):
        before = page("[2] button 'Save', clickable", "StaticText 'old value'")
        after = before.replace("old value", "new value")
        other = page("StaticText 'elsewhere'")
        prepared = run([("click('2')", "http://s/item", before), ("noop()", "http://s/item", after), (None, "http://s/end", other)])
        self.assertIn("new value", render(prepared, "record").split("## EARLIER PAGES")[1])
        self.assertIn("old value", render(prepared, "raw"))
        self.assertNotIn("## CHANGES", render(prepared, "record_nochanges"))
        self.assertIn("## CHANGES", render(prepared, "record_nopages"))

    def test_inputs_exclude_reward_and_agent_reasoning(self):
        data = {"benchmark": "webarena", "agent": "a", "goal": "Save it", "summary_info": {"cum_reward": 0.123456},
                "steps": [{"num": i, "action": a, "url": "http://s/x", "axtree": page("[2] button 'Save', clickable"),
                           "screenshot_path": "s.png", "last_action_error": "", "reasoning": "SECRET-REASONING"}
                          for i, a in enumerate(["click('2')", None])]}
        for arm in INPUT_ARMS:
            text = render(prepare(data), arm, budget=3000)
            self.assertLessEqual(len(text), 3000)
            self.assertNotIn("SECRET-REASONING", text)
            self.assertNotIn("0.123456", text)


if __name__ == "__main__":
    unittest.main()
