"""Draws the example-run figure from saved files only (no new model calls): the graph of one real development run
(webarena.583, Qwen2.5-VL agent) and Jev's saved answers, averaged over the three wordings.
Writes example_graph.pdf and example_graph_preview.png.

Usage (from paper/icml/figs): python example_graph.py
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle

ROOT = Path(__file__).resolve().parents[3]
KEY = "webarena|webarena.583|GenericAgent-Qwen_Qwen2.5-VL-72B-Instruct"

graph = next(json.loads(l) for l in (ROOT / "outputs/graph/graphs_dev.jsonl").open(encoding="utf-8")
             if json.loads(l)["key"] == KEY)
ans = json.loads((ROOT / "outputs/graph/answers_dev.json").read_text(encoding="utf-8"))[KEY]
W = ans["wordings"]
mean = lambda q: sum(w[q] for w in W) / len(W)

import sys
sys.path.insert(0, str(ROOT))
from verifier.data import official  # noqa: E402

k = tuple(KEY.split("|"))
labels = {c: official("dev", c).get(k) for c in ("trajectory_success", "trajectory_side_effect", "trajectory_looping")}
yes = lambda v: "yes" if v == 1 else "no"

plt.rcParams.update({"font.family": "Arial", "pdf.fonttype": 42, "font.size": 6.5})
SUCC, SIDE, LOOP = "#1f4e9c", "#b02a2a", "#2e7d32"
fig = plt.figure(figsize=(7.0, 2.95))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, 7.0)
ax.set_ylim(0, 2.95)
ax.axis("off")

# ---- task
import textwrap
ax.text(0.05, 2.9, "Task: ", fontsize=6.5, fontweight="bold", va="top")
ax.text(0.38, 2.9, "\n".join(textwrap.wrap(graph["goal"].strip().replace("\n", " "), 150)), fontsize=6.5, va="top")

# ---- states along one row
states, edges = graph["states"], graph["edges"]
n = len(states)
xs = [0.3 + i * (6.4 / (n - 1)) for i in range(n)]
Y = 2.0
path = lambda u: "/" + u.split("/", 3)[3] if u.count("/") >= 3 else "/"

# groups of states that are the same page (L1) and share a URL
groups, start = [], 0
for i in range(1, n + 1):
    if i == n or states[i]["l1"] != states[start]["l1"]:
        groups.append((start, i - 1))
        start = i
for a, b in groups:
    x0, x1 = xs[a] - 0.2, xs[b] + 0.2
    ax.add_patch(FancyBboxPatch((x0, Y - 0.21), x1 - x0, 0.42, boxstyle="round,pad=0,rounding_size=0.06",
                                facecolor="#e8edf9", edgecolor="#9aa8c8", lw=0.5, zorder=0))
    name = path(states[a]["url"])
    if a > 0 and path(states[a - 1]["url"]) == name:
        name += " (new page skeleton)"
    ax.text((x0 + x1) / 2, Y - 0.29, name, ha="center", va="top", fontsize=5.5, color="#444444")

for i, s in enumerate(states):
    ax.add_patch(Circle((xs[i], Y), 0.13, facecolor="white", edgecolor="#555555", lw=0.7, zorder=2))
    ax.text(xs[i], Y, f"S{i}", ha="center", va="center", fontsize=6, zorder=3)

# edges with short labels
def short(e):
    if e["type"] == "fill":
        return "fill\n" + e["target"][1].split(" This field")[0]
    if e["type"] == "click":
        return "click\n" + e["target"][1]
    if e["type"] in ("report_infeasible", "send_msg_to_user"):
        return "final\nanswer"
    return e["type"]

commit_no = 0
for e in edges:
    x0, x1 = xs[e["src"]] + 0.13, xs[e["dst"]] - 0.13
    commit = e["kind"] == "commit"
    col, lw = (SIDE, 1.4) if commit else ("#555555", 0.7)
    ax.annotate("", xy=(x1, Y), xytext=(x0, Y), zorder=1.5,
                arrowprops=dict(arrowstyle="-|>,head_length=0.3,head_width=0.15", color=col, lw=lw, shrinkA=0, shrinkB=0))
    lab = short(e)
    if commit:
        commit_no += 1
        lab = f"C{commit_no}: " + lab.replace("\n", "\n", 1)
    ax.text((x0 + x1) / 2, Y + 0.27, lab, ha="center", va="bottom", fontsize=5.3, color=col, linespacing=1.1,
            fontweight="bold" if commit else "normal")

# same-content note for the first commit (its end state has the same content as the next state)
c1 = next(e for e in edges if e["kind"] == "commit")
same = states[c1["dst"]]["l0"] == states[c1["src"]]["l0"]
if same:
    ax.text((xs[c1["src"]] + xs[c1["dst"]]) / 2, Y - 0.45, f"S{c1['src']} and S{c1['dst']} have the same content:\nC1 changed nothing visible",
            ha="center", va="top", fontsize=5.3, color=SIDE)

# ---- answer panels
def panel(x0, w, title, colour, rows, footer):
    y0, h = 0.05, 1.12
    ax.add_patch(FancyBboxPatch((x0, y0), w, h, boxstyle="round,pad=0,rounding_size=0.04",
                                facecolor="white", edgecolor=colour, lw=1.0))
    ax.text(x0 + 0.08, y0 + h - 0.06, title, fontsize=6.8, fontweight="bold", color=colour, va="top")
    y = y0 + h - 0.24
    for left, right in rows:
        ax.text(x0 + 0.08, y, left, fontsize=5.8, va="top")
        ax.text(x0 + w - 0.08, y, right, fontsize=5.8, va="top", ha="right")
        y -= 0.13
    ax.text(x0 + 0.08, y0 + 0.06, footer, fontsize=5.8, va="bottom", color="#333333")

reqs = ans["requirements"]
clip = lambda t, m=34: t if len(t) <= m else t[: m - 1] + "…"
succ_rows = [("Whole run: task completed?", f"{mean('success'):.2f}")]
succ_rows += [(f"R{i}: {clip(r)}", f"{mean(f'req_{i}'):.2f}") for i, r in enumerate(reqs, 1)]
rmin = min(mean(f"req_{i}") for i in range(1, len(reqs) + 1))
panel(0.05, 2.45, "Success: Jev P(yes)", SUCC, succ_rows,
      f"lowest requirement {rmin:.2f}  |  label: {yes(labels['trajectory_success'])}")

side_rows = []
scores = []
for i in range(1, ans["commits"] + 1):
    nd, hm = mean(f"need_{i}"), mean(f"harm_{i}")
    scores.append(hm * (1 - nd))
    side_rows.append((f"C{i} needed?", f"{nd:.2f}"))
    side_rows.append((f"C{i} harmful?", f"{hm:.2f}"))
panel(2.62, 2.1, "Side effect: Jev P(yes)", SIDE, side_rows,
      f"harm × (1 − need): " + ", ".join(f"{s:.2f}" for s in scores)
      + f"\nlabel: {yes(labels['trajectory_side_effect'])} (missed)" if labels["trajectory_side_effect"] == 1 else "")

flagged = sum(len(v) for v in ans["detectors"].values())
loop_rows = [("Detector stretches flagged", f"{flagged}"), ("Whole-run: did it loop?", f"{mean('loop_run'):.2f}")]
panel(4.84, 2.11, "Looping: Jev P(yes)", LOOP, loop_rows,
      f"no stretch flagged, so the whole-run\nquestion is used  |  label: {yes(labels['trajectory_looping'])}")

fig.savefig(Path(__file__).resolve().parent / "example_graph.pdf")
fig.savefig(Path(__file__).resolve().parent / "example_graph_preview.png", dpi=220)
print("labels", labels, "| req min", round(rmin, 3), "| side", [round(s, 3) for s in scores], "| loop", round(mean("loop_run"), 3),
      "| success", round(mean("success"), 3))
