"""List text that differs from the submitted LaTeX source but is not marked with \\rev{}.
usage: python check_marks.py ORIGINAL.tex FILE.tex [FILE.tex ...]"""
import re, sys


def strip_rev(t, mark="\x00"):
    """Replace every \\rev{...} (balanced braces) by a break character."""
    out, i = [], 0
    while (j := t.find("\\rev{", i)) >= 0:
        out.append(t[i:j]); k, d = j + 5, 1
        while d:
            d += {"{": 1, "}": -1}.get(t[k], 0) if t[k - 1] != "\\" else 0
            k += 1
        out.append(mark); i = k
    return "".join(out) + t[i:]


def words(t):
    t = re.sub(r"(?<!\\)%.*", "", t)
    t = re.sub(r"\\(cite|ref|eqref|label|input|includegraphics|begin|end|vspace)(\[[^\]]*\])?\{[^}]*\}", " ", t)
    t = re.sub(r"\\[a-zA-Z]+\*?|\\.", " ", t.replace('\\"i', "i").replace("ï", "i").replace("–", "-"))
    return re.findall(r"\x00|[A-Za-z0-9][A-Za-z0-9.\-]*", re.sub(r"-+", "-", t))


if __name__ == "__main__":
    norm = lambda w: w.lower().strip(".-")
    old = [norm(w) for w in words(open(sys.argv[1], encoding="utf-8").read())]
    N = 3; grams = {tuple(old[i:i + n]) for n in range(1, N + 1) for i in range(len(old))}
    for f in sys.argv[2:]:
        for part in " ".join(words(strip_rev(open(f, encoding="utf-8").read()))).split("\x00"):
            w = part.split(); v = [norm(x) for x in w]; n = min(N, len(v)); bad = set()
            for i in range(len(v) - n + 1):
                if n and tuple(v[i:i + n]) not in grams: bad.update(range(i, i + n))
            if bad:
                i = min(bad); print(f"{f}: ... {' '.join(w[max(0, i - 2):max(bad) + 1])[:220]}")
