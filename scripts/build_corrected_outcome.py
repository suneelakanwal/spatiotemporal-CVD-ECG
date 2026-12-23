"""Create a PRIVATE file: the original CSV, unchanged, plus the corrected outcome and its reason.

    pip install pyreadr==0.5.9
    curl -LO https://cran.r-project.org/src/contrib/riskCommunicator_1.0.1.tar.gz && tar xzf riskCommunicator_1.0.1.tar.gz
    python scripts/build_corrected_outcome.py --data framingham.csv --events riskCommunicator/data/framingham.rda \
        --out framingham_corrected.csv --record reports/corrected_outcome/dataset_record.json

The CSV has no event or date fields, so they are read from the public copy of the source data that was used in
the label audit. No patient, predictor value or original label is replaced. Trains nothing. The record holds counts only.
"""
import argparse
import hashlib
import io
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cvd.data import outcome as oc  # noqa: E402

SOURCE_SHA256 = "2c0e57dc0361b420becf1facec0a054af06c420eae0ae2faf0fdc8591fadb018"
SOURCE = {"url": "https://www.kaggle.com/datasets/aasheesh200/framingham-heart-study-dataset/data", "version": 1,
          "obtained": "downloaded by the authors from this publicly accessible page", "licence_shown_on_kaggle": "Unknown",
          "publication_permission": "not obtained; open question with BioLINCC"}
sha = lambda b: hashlib.sha256(b).hexdigest()


def append_columns(raw, y, status):
    """Add two fields to the end of every line, leaving every original character as it was."""
    text = raw.decode("ascii")
    end = next(v for v in ("\r\n", "\n", "\r") if v in text)  # the Kaggle file uses "\r" alone
    lines = text.split(end)
    tail = [""] if lines[-1] == "" else []
    body = lines[1:-1] if tail else lines[1:]
    if len(body) != len(y) or any("\n" in v or "\r" in v or '"' in v for v in body):
        raise ValueError("unexpected CSV layout")
    return end.join([f"{lines[0]},{oc.CORRECTED},{oc.STATUS}", *(f"{v},{a},{b}" for v, a, b in zip(body, y, status)), *tail]).encode("ascii")


def build(raw, source):
    ours = pd.read_csv(io.BytesIO(raw))
    base = oc.eligible(source)
    y, status = oc.corrected(base.iloc[oc.link(ours, base)])
    oc.check_labels(ours[oc.ORIGINAL], y, status)
    new = append_columns(raw, y, status)
    back = pd.read_csv(io.BytesIO(new))
    if not back[list(ours.columns)].equals(ours):
        raise RuntimeError("an original value changed")
    return ours, y, status, new


def main():
    ap = argparse.ArgumentParser()
    for k in ("data", "events", "out", "record"):
        ap.add_argument("--" + k, required=True)
    a = ap.parse_args()
    raw, out = Path(a.data).read_bytes(), Path(a.out)
    if sha(raw) != SOURCE_SHA256:
        raise SystemExit("this is not the approved source CSV")
    if out.resolve() == Path(a.data).resolve() or out.exists():
        raise SystemExit(f"{out} exists; files are never overwritten")
    import pyreadr  # needed only to build the file, so it is not part of the locked environment
    source = next(iter(pyreadr.read_r(a.events).values())).astype(float)
    ours, y, status, new = build(raw, source)
    with open(out, "xb") as f:
        f.write(new)
    out.chmod(0o400)
    old, st = ours[oc.ORIGINAL], pd.Series(status)
    record = {
        "source_file": SOURCE | {"sha256": SOURCE_SHA256, "bytes": len(raw), "rows": len(ours), "columns": ours.shape[1],
                                 "duplicate_rows": int(ours.duplicated().sum()), "rows_with_any_missing_value": int(ours.isna().any(axis=1).sum()),
                                 "fields": {c: {"dtype": str(ours[c].dtype), "missing": int(ours[c].isna().sum()), "missing_percent": round(100 * ours[c].isna().mean(), 2)} for c in ours}},
        "event_source": {"file": "riskCommunicator 1.0.1 (CRAN), data/framingham.rda", "sha256": sha(Path(a.events).read_bytes()), "use": "PERIOD and PREVCHD for eligibility, the 15 predictors for matching, ANYCHD, TIMECHD, DEATH and TIMEDTH for the outcome"},
        "definition": f"PERIOD == 1 and PREVCHD == 0; ANYCHD == 1 and TIMECHD <= {oc.TEN_YEARS}",
        "derived_file": {"sha256": sha(new), "rows": len(ours), "added_columns": [oc.CORRECTED, oc.STATUS], "location": "private, never committed"},
        "labels": {"original_positive": int(old.sum()), "corrected_positive": int(y.sum()), "disagreements": int((old != y).sum()),
                   "original_1_corrected_0": int(((old == 1) & (y == 0)).sum()), "original_0_corrected_1": int(((old == 0) & (y == 1)).sum()),
                   "disagreements_by_reason": st[(old != y).to_numpy()].value_counts().to_dict(), "status": st.value_counts().to_dict()},
        "source_unchanged_after_build": sha(Path(a.data).read_bytes()) == SOURCE_SHA256}
    Path(a.record).parent.mkdir(parents=True, exist_ok=True)
    Path(a.record).write_text(json.dumps(record, indent=1) + "\n")
    print(json.dumps(record, indent=1))


if __name__ == "__main__":
    main()
