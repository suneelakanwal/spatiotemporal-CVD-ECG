"""PTB-XL preprocessing (Section 3.2) with the official SCP superclass mapping and strat_fold split.

Label rule: a recording enters the five-class (softmax) cohort only if its diagnostic statements map to
exactly one superclass. The multi-label vector of every recording is stored as well.
Windows: 2 s, 1 s stride, 0.5-40 Hz zero-phase Butterworth. Stored in mV before z-scoring so that the
graph descriptors (mean, SD per lead) keep the amplitude information that z-scoring removes.
usage: python prepare_ptbxl.py PTBXL_DIR OUT.npz"""
import ast, json, sys
from multiprocessing import Pool
import numpy as np, pandas as pd, wfdb
from scipy.signal import butter, filtfilt

CLASSES = ["NORM", "MI", "STTC", "CD", "HYP"]
b, a = butter(4, [0.5 / 50, 40 / 50], btype="band")


def load(path):
    s, meta = wfdb.rdsamp(path)
    assert meta["fs"] == 100 and s.shape == (1000, 12), path
    return filtfilt(b, a, np.nan_to_num(s), axis=0).astype(np.float32)


def main():
    root, out = sys.argv[1:3]
    d = pd.read_csv(f"{root}/ptbxl_database.csv")
    s = pd.read_csv(f"{root}/scp_statements.csv", index_col=0)
    s = s[s.diagnostic == 1].diagnostic_class
    lab = [sorted({s[k] for k in ast.literal_eval(c) if k in s.index}) for c in d.scp_codes]
    Y = np.array([[c in l for c in CLASSES] for l in lab], dtype=np.int8)
    n = Y.sum(1)
    assert d.groupby("patient_id").strat_fold.nunique().max() == 1      # no patient in two folds
    with Pool(4) as P:
        X = np.stack(P.map(load, [f"{root}/{f}" for f in d.filename_lr], chunksize=100))
    split = np.where(d.strat_fold <= 8, 0, d.strat_fold - 8)            # 0 train, 1 val (9), 2 test (10)
    np.save(out.replace(".npz", "_X.npy"), X)                            # memory-mapped by the training workers
    np.savez(out, Y=Y, n=n, split=split, patient=d.patient_id.to_numpy(int), ecg_id=d.ecg_id.to_numpy())
    audit = dict(recordings=len(d), patients=int(d.patient_id.nunique()),
                 labels={str(k): int((n == k).sum()) for k in range(5)},
                 norm_plus_pathology=int(((Y[:, 0] == 1) & (n > 1)).sum()), split={})
    for k, name in enumerate(["train", "val", "test"]):
        m = split == k; o = m & (n == 1)
        audit["split"][name] = dict(recordings=int(m.sum()), patients=int(d.patient_id[m].nunique()),
            single=int(o.sum()), single_patients=int(d.patient_id[o].nunique()),
            single_counts=dict(zip(CLASSES, Y[o].sum(0).tolist())), multi_counts=dict(zip(CLASSES, Y[m & (n > 0)].sum(0).tolist())))
    # effect of the paper's window-level SD limits (0.05 / 5 mV)
    W = np.stack([X[:, k * 100:k * 100 + 200].std(1) for k in range(9)], 1)   # (rec, window, lead)
    audit["windows"] = dict(total=int(W.shape[0] * 9), any_lead_below=int((W < .05).any(2).sum()), all_leads_below=int((W < .05).all(2).sum()),
                            any_lead_above_5=int((W > 5).any(2).sum()))
    json.dump(audit, open(out.replace(".npz", "_audit.json"), "w"), indent=1)
    print(json.dumps(audit, indent=1))


if __name__ == "__main__":
    main()
