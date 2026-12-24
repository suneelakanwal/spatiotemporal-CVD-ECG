"""Do the new tests notice real mistakes? Plants one bug at a time in a copy of the code; a named test must fail.

    python scripts/check_new_tests_catch_bugs.py /new/empty/folder
"""
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

M = "cvd/models/gat_bilstm.py"
P = "cvd/data/ptbxl.py"
TESTS = {True: "tests/test_gat_bilstm.py", False: "tests/test_ptbxl_data.py"}
BUGS = [
    ("lead features taken after the z-score, as in the manuscript", P, "np.stack([mean, sd], -1)", "np.stack([z.mean(-2), z.std(-2)], -1)", "only_before"),
    ("a patient may be in two parts", P, "if people[0] & people[1] or people[0] & people[2] or people[1] & people[2]:", "if False:", "patient_separation"),
    ("recordings with several diagnoses forced into one class", P, "Y.sum(1) == 1, Y.argmax(1)", "Y.sum(1) >= 1, Y.argmax(1)", "never_chooses"),
    ("recordings without a superclass counted as normal", P, "((Y[:, 0] == 1) & (Y.sum(1) == 1))", "(Y[:, 1:].sum(1) == 0)", "never_chooses"),
    ("rhythm codes invent a label", P, "if code in mapping.index and", "if True and", "rhythm"),
    ("windows evaluated as if they were patients", P, "return ids, total / np.bincount(where)[:, None]", "return recording, prob", "not_windows"),
    ("noise added to evaluation windows", P, "if rng is not None:", "rng = rng or np.random.default_rng()\n    if True:", "noise"),
    ("one quiet lead removes the window", P, "raw_windows.reshape(*raw_windows.shape[:-2], -1).std(-1)", "raw_windows.std(-2).min(-1)", "whole_segment"),
    ("a recording without usable windows is dropped silently", P, "if len(lost):", "if False:", "loses_every"),
    ("wrong dataset version accepted", P, "if verify and", "if False and", "wrong_or_missing"),
    ("graph edges between different recordings", M, "leads * torch.arange(batch, device=device)", "torch.arange(batch, device=device)", "ptbxl"),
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
