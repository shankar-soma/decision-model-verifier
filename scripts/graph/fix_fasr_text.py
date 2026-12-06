import sys

body, main = sys.argv[1:3]
NEW = "the lowest bound any method reaches is 16.9\\% (Qwen on the truncated raw input, at 35 accepts with 2 wrong); Jev on the truncated raw input reaches 25.2\\%, the frozen graph 28.8\\%, and the record 31.1\\%"
edits = [
    (body, "No method's bound falls below 17\\% on development data (Qwen 16.9\\%, the record 31.1\\%, the frozen graph 28.8\\%).",
     "On development data " + NEW + "."),
    (main, "no method's bound falls below 17\\%; the lowest are Qwen (16.9\\% at 35 accepts, 2 wrong), the record (31.1\\%), and the frozen graph (28.8\\%).",
     NEW + "."),
]
for path, old, new in edits:
    s = open(path, encoding="utf-8").read()
    assert s.count(old) == 1, (path, old[:40])
    open(path, "w", encoding="utf-8", newline="").write(s.replace(old, new))
print("ok")
