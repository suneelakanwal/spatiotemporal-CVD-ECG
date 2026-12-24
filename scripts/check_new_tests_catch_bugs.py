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
T, N, E = "cvd/training/framingham.py", "cvd/training/manuscript.py", "cvd/evaluation/outcome_sensitivity.py"
TESTS = {M: "tests/test_gat_bilstm.py", **dict.fromkeys((O, D, G), "tests/test_framingham_manuscript_data.py"),
         **dict.fromkeys((T, N, E), "tests/test_framingham_manuscript_training.py")}
BUGS = [
    ("attention normalised over senders instead of receivers", M, "at = dst[:, None]", "at = src[:, None]", "equations or sum_to_one"),
    ("graph vector dropped before fusion", M, "(self.gamma, z), (self.delta, c)", "(0 * self.gamma, z), (self.delta, c)", "equations or affects"),
    ("two Bi-LSTM layers instead of three", M, "layers=lstm_layers, attention=attention)", "layers=2, attention=attention)", "counts or settings"),
    ("LayerNorm skipped", M, "h = self.norm(self.lstm(x)[0])", "h = self.lstm(x)[0]", "equations or affects"),
    ("fusion scalar delta applied to the wrong branch", M, "(self.gamma, z), (self.delta, c)", "(self.delta, z), (self.gamma, c)", "equations"),
    ("prediction read from the wrong patient", M, "z = z[target]", "z = z[: len(target)]", "equations"),
    ("focal weights reversed", M, "(alpha * y + (1 - alpha) * (1 - y))", "((1 - alpha) * y + alpha * (1 - y))", "loss"),
    ("unknown outcomes stay in the data as non-events", D, "df = df[~unknown].reset_index(drop=True)", "pass", "unknown_outcomes"),
    ("deaths treated as censored", O, "ended, t = status == ENDED,", "ended, t = np.isin(status, (ENDED, DIED)),", "weights"),
    ("robust scaling fitted on the rows being transformed", D, "return ((self.impute(X) - self.centre_)", "return ((self.impute(X) - self.impute(X).median())", "robust"),
    ("held-out patients send messages", G, "pairs[(j, n + r)] = d  ", "pairs[(j, n + r)] = pairs[(n + r, j)] = d  ", "send or change_anyone"),
    ("graph between training patients is not symmetric", G, "pairs[(j, i)] = pairs[(i, j)] = d", "pairs[(j, i)] = d", "send"),
    ("synthetic patients send messages", N, "self.S = S\n", "self.S = Z\n", "scaler_smote or never_send"),
    ("a batch sees only its direct neighbours", N, "e = self.incoming(inner)", "e = self.incoming(batch)", "whole_graph"),
    ("last epoch kept instead of the best", N, "self.model.load_state_dict(state)\n", "pass\n", "early_stopping"),
    ("class weights reversed", N, "0.5 / share", "0.5 / share[::-1].copy()", "class_weights_enter"),
    ("dropout active during prediction", N, "self.model.eval()", "self.model.train()", "test_patient_cannot or early_stopping"),
    ("last incomplete batch is lost", N, ".split(self.cfg[\"batch\"])", ".split(self.cfg[\"batch\"])[:-1]", "used_once"),
    ("scaler fitted on validation patients too", T, "fit(X_fit)\n    space", "fit(pd.concat([X_fit, *held]))\n    space", "scaler_smote"),
    ("test fold scored without the lock", T, "frozen = protocol.require_frozen(cfg, lock)", "frozen = {}", "need_the_lock and proposed"),
    ("training settings missing from the run hash", T, "\"manuscript\": cfg.get(\"manuscript\"), ", "", "changed_training"),
    ("unknown patients counted with full weight", E, "every = every_assignment(y, s, unknown, 1 / folds)", "every = every_assignment(y, s, unknown, 1.0)", "by_hand"),
    ("limits ignore pairs of unknown patients", E, "+ u**2 * ((Z @ among) * (1 - Z)).sum(1)", "", "scikit"),
    ("early deaths counted as alive", E, "(outcome.NONE, outcome.LATER)", "(outcome.NONE, outcome.LATER, outcome.DIED)", "by_hand"),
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
