"""Draws Figure 1 (the whole system) with matplotlib and writes system.pdf (vector, for the paper) and
system_preview.png (for checking). Drawn at final size, so font sizes are the sizes printed in the paper.

Usage (from paper/icml/figs): python system_diagram.py
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

plt.rcParams.update({"font.family": "Arial", "pdf.fonttype": 42, "font.size": 6.5})

W, H = 7.0, 3.55
SUCC, SIDE, LOOP = "#1f4e9c", "#b02a2a", "#2e7d32"
FILL = {"data": "#eeeeee", "code": "#e8edf9", "gpt": "#efe6f6", "emb": "#dff1ef", "white": "white", "jev": "#fbe3c8"}
GREY = "#555555"
LINE = 6.5 * 1.28 / 72  # line height in inches at 6.5 pt

fig = plt.figure(figsize=(W, H))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W)
ax.set_ylim(0, H)
ax.axis("off")


def box(x0, y0, w, h, lines, fill="white", edge="#777777", lw=0.6, round_=0.03):
    """lines: list of (text, size, weight, colour). Stacked and centred."""
    ax.add_patch(FancyBboxPatch((x0, y0), w, h, boxstyle=f"round,pad=0,rounding_size={round_}",
                                facecolor=FILL.get(fill, fill), edgecolor=edge, linewidth=lw, zorder=2))
    heights = [s * 1.28 / 72 for _, s, _, _ in lines]
    y = y0 + h / 2 + sum(heights) / 2
    for (t, s, wt, c), hh in zip(lines, heights):
        y -= hh
        ax.text(x0 + w / 2, y + hh * 0.45, t, ha="center", va="center", fontsize=s, fontweight=wt, color=c, zorder=3)
    return (x0, y0, w, h)


def L(t, s=6.5, wt="normal", c="black"):
    return (t, s, wt, c)


def arrow(x0, y0, x1, y1, c="#555555", lw=0.7, dashed=False):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0), zorder=1.5,
                arrowprops=dict(arrowstyle="-|>,head_length=0.35,head_width=0.18", color=c, lw=lw,
                                linestyle=(0, (3, 2)) if dashed else "-", shrinkA=0, shrinkB=0))


def line(xs, ys, c="#555555", lw=0.7):
    ax.plot(xs, ys, color=c, lw=lw, zorder=1.5, solid_capstyle="butt")


# ---------------- columns (x0, width)
IN, TX, Q, JV, CB, SC = (0.05, 0.72), (0.98, 1.12), (2.32, 1.72), (4.2, 0.36), (4.72, 1.2), (6.12, 0.84)
mid = lambda c: c[0] + c[1] / 2
right = lambda c: c[0] + c[1]

# ---------------- heads
for c, t in ((IN, "Input"), (TX, "1. Code builds\nthe text"), (Q, "2. One small question\nat a time"),
             (JV, "3. Jev\ngives\nP(yes)"), (CB, "4. A fixed rule\ncombines answers"), (SC, "5. Score\n(test AUROC)")):
    ax.text(mid(c), 3.38, t, ha="center", va="center", fontsize=7, fontweight="bold", color="#333333", linespacing=1.15)

# ---------------- bands
for y0, y1, name in ((2.66, 3.18, "Stage 1"), (1.29, 2.6, "Stage 2"), (0.86, 1.23, "Free signal")):
    ax.add_patch(FancyBboxPatch((0.9, y0), 6.08 - 0.9 + 0.0, y1 - y0, boxstyle="round,pad=0,rounding_size=0.05",
                                facecolor="#f6f6f6", edgecolor="#dddddd", lw=0.5, zorder=0))

# ---------------- Jev column
ax.add_patch(FancyBboxPatch((JV[0], 1.33), JV[1], 3.16 - 1.33, boxstyle="round,pad=0,rounding_size=0.04",
                            facecolor=FILL["jev"], edgecolor="#c77d2a", lw=0.7, zorder=0.5))

# ---------------- input
box(IN[0], 1.45, IN[1], 1.15, [L("Recorded", 7, "bold"), L("run", 7, "bold"), L(""), L("task"), L("actions"), L("pages"),
                               L("final answer")], fill="data")

# ---------------- rows: (y centre, question, count, colour, rule)
QH = 0.25
rows1 = [(3.04, "Was the task completed?", "one per run", SUCC, ["the yes probability"]),
         (2.79, "Did change Cn do something unwanted?", "one per listed change", SIDE, ["highest change score"])]
rows2 = [(2.31, "Is requirement Rk met?", "one per requirement", SUCC, ["lowest requirement score"]),
         (2.03, "Was commit Cn needed? Did it harm?", "two per commit edge", SIDE, ["harm × (1 − need),", "highest per event"]),
         (1.75, "Did revisited page Pk change?", "one per revisited page", SIDE, ["joins the event of its commit"]),
         (1.47, "Is flagged stretch Sk a loop?", "one per stretch a detector flags", LOOP, ["highest stretch score", "(else a whole-run question)"])]

# texts
rec = box(TX[0], 2.7, TX[1], 0.44, [L("Short record (Stage 1)", 7, "bold"), L("timeline, pages,"), L("changes C1, C2, …")], fill="code")
gpt = box(TX[0], 2.2, TX[1], 0.3, [L("GPT lists requirements"), L("R1, R2, … (task text only)", 6)], fill="gpt")
graph = box(TX[0], 1.33, TX[1], 0.72, [L("Run graph (Stage 2)", 7, "bold"), L("pages = states"), L("actions = edges"),
                                        L("commit edges = the"), L("Stage 1 change list")], fill="code")
emb = box(TX[0], 0.9, TX[1], 0.29, [L("Page embeddings", 7, "bold"), L("one vector per page")], fill="emb")

scores = {SUCC: box(SC[0], 2.62, SC[1], 0.44, [L("Success", 7.5, "bold", SUCC), L("record .908"), L("graph .893–.913")], edge=SUCC, lw=1.1),
          SIDE: box(SC[0], 1.87, SC[1], 0.44, [L("Side effect", 7.5, "bold", SIDE), L("record .726"), L("graph .684")], edge=SIDE, lw=1.1),
          LOOP: box(SC[0], 0.9, SC[1], 0.62, [L("Looping", 7.5, "bold", LOOP), L("graph .927"), L("+ revisits .936†"),
                                               L("3-action rule .918†")], edge=LOOP, lw=1.1)}

def target(colour, y):
    x0, y0, w, h = scores[colour]
    return x0, min(max(y, y0 + 0.08), y0 + h - 0.08)

for rows in (rows1, rows2):
    for y, qt, cnt, col, rule in rows:
        box(Q[0], y - QH / 2, Q[1], QH, [L(qt), L(cnt, 5.5, "normal", "#666666")], edge=col, lw=1.0)
        arrow(right(Q), y, CB[0], y)
        box(CB[0], y - 0.11, CB[1], 0.22, [L(r, 6) for r in rule])
        tx, ty = target(col, y)
        arrow(right(CB), y, tx, ty, c=col, lw=0.8)

# free signal row
yf = 1.045
box(Q[0], yf - QH / 2, Q[1], QH, [L("find returns to a near-identical page"), L("no question asked", 5.5, "normal", "#666666")], fill="emb")
arrow(right(Q), yf, CB[0], yf, dashed=True)
ax.text(mid(JV), yf + 0.07, "no decision model", ha="center", va="bottom", fontsize=5.5, color="#666666")
box(CB[0], yf - 0.11, CB[1], 0.22, [L("share of steps that return", 6)], edge=LOOP, lw=1.0)
arrow(right(CB), yf, *target(LOOP, yf), c=LOOP, lw=0.8)

# ---------------- feeder lines
bx = right(IN) + 0.1
line([right(IN), bx], [2.0, 2.0])
line([bx, bx], [2.92, 1.045])
for y, (x0, y0, w, h) in ((2.92, rec), (1.69, graph), (1.045, emb)):
    arrow(bx, y, x0, y)
arrow(bx, 2.35, gpt[0], 2.35, dashed=True)
arrow(mid(TX), gpt[1], mid(TX), graph[1] + graph[3])

qb = right(TX) + 0.11
for (x0, y0, w, h), rows in ((rec, rows1), (graph, rows2)):
    ys = [r[0] for r in rows]
    line([right(TX), qb], [y0 + h / 2, y0 + h / 2])
    line([qb, qb], [min(ys), max(ys)])
    for y in ys:
        arrow(qb, y, Q[0], y)
arrow(right(TX), yf, Q[0], yf)

# ---------------- legend
lx, ly = 0.05, 0.55
for name, key in (("run data", "data"), ("built by code", "code"), ("GPT", "gpt"), ("embeddings", "emb"), ("decision model", "jev")):
    ax.add_patch(FancyBboxPatch((lx, ly - 0.04), 0.13, 0.08, boxstyle="round,pad=0,rounding_size=0.015",
                                facecolor=FILL[key], edgecolor="#777777", lw=0.5))
    ax.text(lx + 0.17, ly, name, va="center", fontsize=6)
    lx += 0.17 + len(name) * 0.034 + 0.14
ax.text(lx + 0.1, ly, "border colour = label:", va="center", fontsize=6)
lx += 0.1 + 0.95
for name, col in (("success", SUCC), ("side effect", SIDE), ("looping", LOOP)):
    line([lx, lx + 0.18], [ly, ly], c=col, lw=1.4)
    ax.text(lx + 0.22, ly, name, va="center", fontsize=6)
    lx += 0.22 + len(name) * 0.034 + 0.12
ax.text(lx + 0.05, ly, "† exploratory", va="center", fontsize=6)

ax.set_ylim(0.45, H)
fig.set_size_inches(W, H - 0.45)
fig.savefig(Path(__file__).resolve().parent / "system.pdf")
fig.savefig(Path(__file__).resolve().parent / "system_preview.png", dpi=220)
print("wrote system.pdf, system_preview.png")
