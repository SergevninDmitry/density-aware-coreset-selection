"""Count words in the main text of the research report (per chapter and total).

Only the part between the MAIN TEXT START / END markers counts; TODO notes,
figure/table placeholders, LaTeX formulas and table rows are excluded.

    python report/wordcount.py [report/research_report.md]
"""
import re
import sys
from pathlib import Path

path = Path(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).with_name("research_report.md"))
text = path.read_text(encoding="utf-8")
text = text.split("<!-- MAIN TEXT START", 1)[1].split("<!-- MAIN TEXT END", 1)[0]
text = re.sub(r"\$\$.*?\$\$", " ", text, flags=re.S)  # display formulas
text = re.sub(r"\$[^$]+\$", " x ", text)  # inline formulas count as one word

chapters, current = {}, None
for line in text.splitlines():
    if line.startswith("## "):
        current = line[3:].strip()
        chapters[current] = 0
        continue
    if current is None or line.startswith(("> TODO", "|", "<!--")):
        continue
    words = re.findall(r"[A-Za-z0-9][\w'’.-]*", line)
    chapters[current] += len(words)

for name, n in chapters.items():
    print(f"{n:6d}  {name}")
print(f"{sum(chapters.values()):6d}  TOTAL (target >= 5000)")
