"""Number the bibliography in citation order. usage: python refs.py  (reads references.json and the sections, writes bibliography.tex)"""
import json, re, sys
B = json.load(open("references.json")); order = []
src = "".join(open(f).read() for f in sys.argv[1:])
for m in re.finditer(r"\\cite\{([^}]*)\}", src):
    for k in m.group(1).split(","):
        if k.strip() not in order: order.append(k.strip())
missing = [k for k in order if k not in B]; assert not missing, missing
open("bibliography.tex", "w").write("\\begin{thebibliography}{99}\n" + "".join(f"\\bibitem{{{k}}} {B[k]}\n" for k in order) + "\\end{thebibliography}\n")
print(len(order), "references; not cited:", [k for k in B if k not in order])
