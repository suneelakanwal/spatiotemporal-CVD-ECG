"""Do the new tests notice real mistakes? Plants one bug at a time in a copy of the code; a named test must fail.

    python scripts/check_new_tests_catch_bugs.py /new/empty/folder
"""
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

M = "cvd/models/gat_bilstm.py"
P, T, E = "cvd/data/ptbxl.py", "cvd/training/ptbxl.py", "cvd/evaluation/ptbxl.py"
TESTS = {M: "tests/test_gat_bilstm.py", P: "tests/test_ptbxl_data.py", T: "tests/test_ptbxl_training.py", E: "tests/test_ptbxl_training.py"}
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
    ("fold 10 read without the lock", T, "        protocol.require_frozen(cfg, lock)\n    verify", "        pass\n    verify", "fold_10"),
    ("test stage ignores the lock", T, "frozen = protocol.require_frozen(cfg, lock)", "frozen = {}", "way_around"),
    ("a changed model is accepted", T, 'if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != sel["checkpoint_sha256"]:', "if False:", "way_around"),
    ("lead scaling fitted on validation windows", T, "model.fit_scaler(part)", "model.fit_scaler(vpart)", "scaler"),
    ("noise also added in validation", T, "model(part.windows(i, x)) for i", "model(part.windows(i, x), torch.randn(len(i), 200, 12)) for i", "noise_is"),
    ("the last epoch is kept instead of the best", T, 'model.net.load_state_dict(best["net"])', "pass", "kept_epoch"),
    ("dropout active during prediction", T, "model.net.eval()", "model.net.train()", "kept_epoch or interrupted"),
    ("random state lost at an interruption", T, 'torch.set_rng_state(s["random"]["cpu"].cpu())', "pass", "interrupted"),
    ("batch order lost at an interruption", T, 'order.set_state(s["random"]["order"].cpu())', "pass", "interrupted"),
    ("a saved state of other settings is continued", T, 'if s["stamp"] != stamp:', "if False:", "saved_state"),
    ("screening uses NORM instead of NORM only", T, "ptbxl.normal(part.Y)])", "part.Y[:, 0]])", "come_from_fold_9"),
    ("five-class labels shifted to the wrong recordings", T, "new.rec = torch.tensor(rows[new.recording], device=device)", "new.rec = torch.tensor(new.recording, device=device)", "secondary"),
    ("bootstrap draws recordings instead of patients", E, "np.unique(d.patient_id, return_inverse=True)[1], d.patient_id.nunique()", "np.arange(len(d)), len(d)", "draws_patients"),
    ("screening view counted in the macro average", E, 'for k in CLASSES], 0)       # five', 'for k in TARGETS], 0)       # five', "scikit"),
    ("variation between seeds ignored", E, "lo, hi = adjusted_interval(m, draws, d)", "lo, hi = adjusted_interval(m, draws, d[:1])", "decision_rule"),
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
    o = subprocess.run([sys.executable, "-W", "ignore", "-m", "pytest", "-q", "-p", "no:cacheprovider", TESTS[f], "-k", key], cwd=d, capture_output=True, text=True).stdout
    failed = [l.split("::")[1].split(" - ")[0] for l in o.splitlines() if l.startswith("FAILED")]
    return name, failed or "NOT DETECTED " + o[-300:]


if __name__ == "__main__":
    for name, f, old, _, _ in BUGS:
        assert (R / f).read_text().count(old) == 1, (name, "the line to change was not found exactly once")
    work = Path(sys.argv[1]).resolve()
    if work.exists():
        sys.exit(f"{work} exists; give a new folder")
    with ThreadPoolExecutor(int(sys.argv[2]) if len(sys.argv) > 2 else 2) as pool:
        results = list(pool.map(lambda i: go(work, i), range(len(BUGS))))
    for r in results:
        print(*r)
    sys.exit(any(isinstance(r[1], str) for r in results))
