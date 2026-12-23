"""Do the new tests notice real mistakes? Plants one bug at a time in a copy of the code; a named test must fail.

    python scripts/check_new_tests_catch_bugs.py /new/empty/folder
"""
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

M = "cvd/models/gat_bilstm.py"
O, D, G = "cvd/data/outcome.py", "cvd/data/framingham.py", "cvd/graphs/patients.py"
TESTS = {True: "tests/test_gat_bilstm.py", False: "tests/test_framingham_manuscript_data.py"}
BUGS = [
    ("attention normalised over senders instead of receivers", M, "at = dst[:, None]", "at = src[:, None]", "equations or sum_to_one"),
    ("graph vector dropped before fusion", M, "[self.gamma * z, self.delta * c]", "[0 * self.gamma * z, self.delta * c]", "equations or affects"),
    ("two Bi-LSTM layers instead of three", M, "layers=3", "layers=2", "counts or settings"),
    ("LayerNorm skipped", M, "h = self.norm(self.lstm(x)[0])", "h = self.lstm(x)[0]", "equations or affects"),
    ("fusion scalar delta applied to the wrong branch", M, "[self.gamma * z, self.delta * c]", "[self.delta * z, self.gamma * c]", "equations"),
    ("prediction read from the wrong patient", M, "self.fusion(z[target], c)", "self.fusion(z[: len(target)], c)", "equations"),
    ("focal weights reversed", M, "(alpha * y + (1 - alpha) * (1 - y))", "((1 - alpha) * y + alpha * (1 - y))", "loss"),
    ("unknown outcomes stay in the data as non-events", D, "df = df[~unknown].reset_index(drop=True)", "pass", "unknown_outcomes"),
    ("deaths treated as censored", O, "ended, t = status == ENDED,", "ended, t = np.isin(status, (ENDED, DIED)),", "weights"),
    ("robust scaling fitted on the rows being transformed", D, "return ((self.impute(X) - self.centre_)", "return ((self.impute(X) - self.impute(X).median())", "robust"),
    ("held-out patients send messages", G, "pairs[(j, n + r)] = d  ", "pairs[(j, n + r)] = pairs[(n + r, j)] = d  ", "send or change_anyone"),
    ("graph between training patients is not symmetric", G, "pairs[(j, i)] = pairs[(i, j)] = d", "pairs[(j, i)] = d", "send"),
]
R=Path(__file__).resolve().parents[1]


def go(work, i):
    name, f, old, new, key = BUGS[i]
    d = work / str(i)
    for x in ("cvd", "tests", "configs", "scripts"):
        shutil.copytree(R / x, d / x, ignore=shutil.ignore_patterns("__pycache__"))
    s = (d / f).read_text()
    assert s.count(old) == 1, (name, s.count(old))
    (d / f).write_text(s.replace(old, new))
    o = subprocess.run([sys.executable, "-W", "ignore", "-m", "pytest", "-q", "-p", "no:cacheprovider", TESTS[f == M], "-k", key], cwd=d, capture_output=True, text=True).stdout
    failed = [l.split("::")[1].split(" - ")[0] for l in o.splitlines() if l.startswith("FAILED")]
    return name, failed or "NOT DETECTED " + o[-300:]


if __name__ == "__main__":
    work = Path(sys.argv[1]).resolve()
    if work.exists():
        sys.exit(f"{work} exists; give a new folder")
    with ThreadPoolExecutor(int(sys.argv[2]) if len(sys.argv) > 2 else 2) as pool:
        results = list(pool.map(lambda i: go(work, i), range(len(BUGS))))
    for r in results:
        print(*r)
    sys.exit(any(isinstance(r[1], str) for r in results))
