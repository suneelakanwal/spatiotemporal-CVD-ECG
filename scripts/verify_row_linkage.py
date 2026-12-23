"""Row-by-row proof that every corrected label belongs to the right participant. Trains nothing.

    python scripts/verify_row_linkage.py --data framingham.csv --events riskCommunicator/data/framingham.rda \
        --corrected framingham_corrected.csv --private linkage_private.csv --out reports/corrected_outcome/linkage.json
    (--second SECOND.csv repeats everything with another public copy of the event file)

Every CSV row is linked in two independent ways: by VALUES (all 15 predictors) and by POSITION (row number against
participants in RANDID order, no value used). The original label, used by neither, is a third check.
--private holds one line per patient and must never be published; --out holds counts and one SHA-256 fingerprint of the
private table. Anyone with the same input files can regenerate the table and compare fingerprints.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cvd.data import outcome as oc  # noqa: E402

P = list(oc.SOURCE_NAMES)
sha = lambda b: hashlib.sha256(b).hexdigest()


def coded(ours, base):
    """The 15 predictors of both tables as integers; missing is a value of its own."""
    t = pd.DataFrame({k: base[v] for k, v in oc.SOURCE_NAMES.items()}).assign(male=(base.SEX == 1).astype(float))
    grid = lambda d: np.where(d[P].isna(), -1, (d[P].astype(float) * 10000).round()).astype(np.int64)
    return grid(ours), grid(t)


def differing_fields(A, B, chunk=300):
    """[rows of A, rows of B]: number of predictors on which two records differ."""
    return np.vstack([(A[i:i + chunk, None] != B[None]).sum(2, dtype=np.int8) for i in range(0, len(A), chunk)])


def verify(ours, corrected, source, seed=0):
    first = source[source.PERIOD == 1]
    base = oc.eligible(source).sort_values("RANDID", kind="stable").reset_index(drop=True)
    A, B = coded(ours, base)
    D = differing_fields(A, B)
    exact = D == 0
    per_row, per_source = exact.sum(1), exact.sum(0)
    r = {"eligible_participants_in_source": len(base), "csv_rows": len(ours), "values": {
        "matched to exactly one participant": int((per_row == 1).sum()), "unmatched": int((per_row == 0).sum()), "ambiguous (several participants fit)": int((per_row > 1).sum()),
        "participants used by more than one row": int((per_source > 1).sum()), "participants without a row": int((per_source == 0).sum()),
        "duplicate records in the csv": int(pd.DataFrame(A).duplicated().sum()), "duplicate records in the source": int(pd.DataFrame(B).duplicated().sum())}}
    if not ((per_row == 1).all() and (per_source == 1).all()):
        return r | {"reliable": False}, None
    hit = exact.argmax(1)
    near = np.where(exact, 99, D).min(1)
    r["values"]["closest wrong participant, number of differing predictors"] = {str(k): int((near == k).sum()) for k in np.unique(near)}
    one = [i for i in range(len(P)) if len(np.unique(np.delete(B, i, 1), axis=0)) == len(B)]
    r["values"]["predictors that can be left out singly with every participant still unique"] = len(one)
    same_place = hit == np.arange(len(ours))
    r["position"] = {"rows whose position gives the same participant as their values": int(same_place.sum()), "rows where the two methods disagree": int((~same_place).sum())}

    b, old = base.iloc[hit].reset_index(drop=True), ours[oc.ORIGINAL].to_numpy()
    rule = (b.TIMECHD <= oc.TEN_YEARS).to_numpy(int)
    rng = np.random.default_rng(seed)
    wrong = [int((rule[rng.permutation(len(rule))] != old).sum()) for _ in range(1000)]
    r["original_label"] = {"rule": "TenYearCHD == (TIMECHD <= 3650) for the linked participant; not used for linking", "rows that agree": int((rule == old).sum()),
                           "rows that disagree": int((rule != old).sum()), "disagreements if participants were linked at random, smallest of 1000": min(wrong), "average": round(float(np.mean(wrong)), 1)}
    want = ((b.ANYCHD == 1) & (b.TIMECHD <= oc.TEN_YEARS)).to_numpy(int)
    got = corrected[oc.CORRECTED].to_numpy()
    r["corrected_label"] = {"rows equal to ANYCHD == 1 and TIMECHD <= 3650 of the linked participant": int((want == got).sum()), "rows that differ": int((want != got).sum()),
                            "rows whose original 16 values are unchanged": int((corrected[ours.columns].fillna(-1) == ours.fillna(-1)).all(axis=1).sum())}
    held = first[first.PREVCHD == 1]
    r["excluded_participants"] = {"CHD at baseline": len(held), "of whom appear in the csv": int((differing_fields(coded(ours, held.reset_index(drop=True))[1], A) == 0).any(1).sum())}
    link = pd.DataFrame({"csv_row": np.arange(len(ours)) + 1, "RANDID": b.RANDID.astype(int), "by_values": 1, "by_position": same_place.astype(int), "closest_other_differs_in": near,
                         "ANYCHD": b.ANYCHD.astype(int), "TIMECHD": b.TIMECHD.astype(int), "original": old, "corrected": got, "status": corrected[oc.STATUS]})
    r["reliable"] = bool(same_place.all() and (rule == old).all() and (want == got).all() and r["corrected_label"]["rows whose original 16 values are unchanged"] == len(ours)
                         and r["excluded_participants"]["of whom appear in the csv"] == 0)
    return r, link


def main():
    ap = argparse.ArgumentParser()
    for k in ("data", "events", "corrected", "private", "out"):
        ap.add_argument("--" + k, required=True)
    ap.add_argument("--second")
    a = ap.parse_args()
    if ROOT in Path(a.private).resolve().parents:
        raise SystemExit("keep the private table outside the repository")
    import pyreadr
    source = next(iter(pyreadr.read_r(a.events).values())).astype(float)
    ours, corrected = pd.read_csv(a.data), pd.read_csv(a.corrected)
    r, link = verify(ours, corrected, source)
    out = {"files_sha256": {k: sha(Path(getattr(a, k)).read_bytes()) for k in ("data", "events", "corrected")}} | r
    if link is not None:
        text = link.to_csv(index=False, lineterminator="\n").encode()
        Path(a.private).write_bytes(text)
        Path(a.private).chmod(0o400)
        out["private_table_sha256"] = sha(text)
        if a.second:
            r2, link2 = verify(ours, corrected, pd.read_csv(a.second).astype(float))
            out["second_copy"] = {"file_sha256": sha(Path(a.second).read_bytes()), "reliable": r2["reliable"], "same_private_table": link2 is not None and link2.equals(link)}
    print(json.dumps(out, indent=1))
    Path(a.out).write_text(json.dumps(out, indent=1) + "\n")
    if not r["reliable"]:
        raise SystemExit("STOP: the link is not reliable")


if __name__ == "__main__":
    main()
