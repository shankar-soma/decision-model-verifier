from __future__ import annotations

import json

from verifier.models import digest
from verifier.questions import (CHANGE_QUESTION, CHECKLIST, DATA_NOTE, LLM_SUFFIX, PROMPTS, REVIEW_PROMPT,
                                SIDE_QUESTION, suffix)
from verifier.records import CHANGE_ARMS

def questions_for(count: int, arm: str, qset: str, prompt: str) -> dict[str, str]:
    """count = number of changes listed for the run."""
    if qset.startswith("review"):
        return {"unwanted": REVIEW_PROMPT}
    if qset.startswith("change"):
        return {"unwanted": CHANGE_QUESTION.format(n=int(qset[len("change"):])) + DATA_NOTE}  # Jev's exact wording
    if qset == "main":
        return {"success": PROMPTS[prompt]}
    if qset == "side":
        return {"side_effect": SIDE_QUESTION + DATA_NOTE}
    # "full": one request carries the success question, the checklist and the side-effect questions.
    out = {"success": PROMPTS[prompt], **{n: q + DATA_NOTE for n, q in CHECKLIST.items()},
           "side_effect": SIDE_QUESTION + DATA_NOTE}
    if arm in CHANGE_ARMS:
        for n in range(1, count + 1):
            out[f"change_{n}"] = CHANGE_QUESTION.format(n=n) + DATA_NOTE
    return out


def request_content(row: dict, arm: str, qset: str, prompt: str) -> tuple[str, dict[str, str]]:
    """(text sent, questions) for a prepared run."""
    if qset.startswith("review"):
        n = int(qset[len("review"):])
        others = [c for i, c in enumerate(row["changes"], 1) if i != n]
        text = (f"{row['head']}\n\n## ACTION UNDER REVIEW\n{row['changes'][n - 1]}"
                f"\n\n## OTHER CHANGES IN THIS RUN\n" + ("\n".join(others) or "(none)"))
    else:
        text = row["texts"][arm]
    return text, questions_for(len(row["changes"]), arm, qset, prompt)


def system_prompt(qset: str, questions: dict[str, str]) -> str:
    """The LLM's instructions. Jev takes the questions directly and needs none."""
    if qset.startswith("review"):
        return questions["unwanted"]
    if qset == "side" or qset.startswith("change"):
        question = questions["side_effect" if qset == "side" else "unwanted"]
        return "You judge the recorded run of a web agent. " + question + suffix("it did", "it did not")
    return questions["success"] + LLM_SUFFIX


def request_id(model: str, key: tuple, arm: str, qset: str, questions: dict, text: str) -> str:
    return digest(model, "|".join(key), arm, qset, json.dumps(questions), text)


def request_name(kind: str, arm: str, qset: str, prompt: str) -> str:
    return f"{kind}|{arm}|{qset}|{prompt if qset in ('main', 'full') else ''}"
