import re
import sys

s = open(sys.argv[1], encoding="utf-8").read()
body = s[s.index(r"\begin{abstract}"):s.index(r"\section*{Individual Contributions}")]
floats = re.findall(r"\\begin\{((?:table|figure)\*?)\}", body)
text = re.sub(r"\\begin\{((?:table|figure)\*?)\}.*?\\end\{\1\}", "", body, flags=re.S)
text = re.sub(r"\\[a-zA-Z]+\*?", " ", text)
print("main body words (no floats):", len(re.findall(r"[A-Za-z0-9][\w.,'-]*", text)))
print("floats:", floats)
