p = "example_graph.py"
s = open(p, encoding="utf-8").read()
rep = [
 ('fig = plt.figure(figsize=(7.0, 2.75))', 'fig = plt.figure(figsize=(7.0, 2.95))'),
 ('ax.set_ylim(0, 2.75)', 'ax.set_ylim(0, 2.95)'),
 ('ax.text(0.05, 2.66, "Task: "', 'ax.text(0.05, 2.9, "Task: "'),
 ('ax.text(0.38, 2.66, graph["goal"].strip().replace("\n", " "), fontsize=6.5, va="top")',
  'import textwrap\nax.text(0.38, 2.9, "\n".join(textwrap.wrap(graph["goal"].strip().replace("\n", " "), 150)), fontsize=6.5, va="top")'),
 ('Y = 1.78', 'Y = 2.0'),
 ('same = states[c1["dst"]]["l0"] == states[c1["dst"] + 1]["l0"] if c1["dst"] + 1 < n else False',
  'same = states[c1["dst"]]["l0"] == states[c1["src"]]["l0"]'),
 ('f"S{c1[\'dst\']} and S{c1[\'dst\'] + 1}: same content\n(C1 changed nothing visible)"',
  'f"S{c1[\'src\']} and S{c1[\'dst\']} have the same content:\nC1 changed nothing visible"'),
 ('    y0, h = 0.05, 0.95', '    y0, h = 0.05, 1.12'),
]
for a, b in rep:
    assert a in s, a
    s = s.replace(a, b)
# label groups: same URL as the previous group -> say the skeleton changed
a = '    ax.text((x0 + x1) / 2, Y - 0.29, path(states[a]["url"]), ha="center", va="top", fontsize=5.5, color="#444444")'
b = ('    name = path(states[a]["url"])\n'
     '    if a > 0 and path(states[a - 1]["url"]) == name:\n'
     '        name += " (new page skeleton)"\n'
     '    ax.text((x0 + x1) / 2, Y - 0.29, name, ha="center", va="top", fontsize=5.5, color="#444444")')
assert a in s
s = s.replace(a, b)
open(p, "w", encoding="utf-8").write(s)
print("ok")
