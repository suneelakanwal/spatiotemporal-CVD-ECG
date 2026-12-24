"""PTB-XL 1.0.3: official labels, official patient-level folds, windows and network inputs.

There is no fallback of any kind: a missing file, an unexpected file or a missing label stops the run.
"""
import ast
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt

CLASSES = ("NORM", "MI", "STTC", "CD", "HYP")
SHA256 = {"ptbxl_database.csv": "7600de9c1b27d181d850b3c6038a35d7c3ddb6bb33b702e3a20252a6859d216b",
          "scp_statements.csv": "ad05b0b1fcae83bb1230755ad9cfc7c96f303feddc08a4a9ad5bdc9ca63bac8f"}
RATE, WINDOW, STRIDE = 100, 200, 100          # 2 s windows, 1 s step
BAND = butter(4, (0.5, 40), "bandpass", fs=RATE, output="sos")
LOW, HIGH, NOISE = 0.05, 5.0, 0.01            # mV


def tables(folder, verify=True):
    """The two official tables. `verify` compares their checksums with those published by PhysioNet."""
    for name, want in SHA256.items():
        if verify and hashlib.sha256((Path(folder) / name).read_bytes()).hexdigest() != want:
            raise ValueError(f"{name} is not the file of PTB-XL 1.0.3")
    db = pd.read_csv(Path(folder) / "ptbxl_database.csv", index_col="ecg_id")
    st = pd.read_csv(Path(folder) / "scp_statements.csv", index_col=0)
    return db, st[st.diagnostic == 1].diagnostic_class


def superclasses(db, mapping, min_likelihood=None):
    """Multi-label targets [recordings, 5]. A superclass is present if any of its diagnostic codes is listed.

    Codes with likelihood 0 ("unknown") count, as in the official example. min_likelihood=1 drops them (sensitivity).
    """
    if set(mapping) != set(CLASSES):
        raise ValueError("unexpected diagnostic classes")
    out = np.zeros((len(db), 5), dtype=int)
    for i, codes in enumerate(db.scp_codes.map(ast.literal_eval)):
        for code, likelihood in codes.items():
            if code in mapping.index and (min_likelihood is None or likelihood >= min_likelihood):
                out[i, CLASSES.index(mapping[code])] = 1
    return out


def single_label(Y):
    """Secondary task: class number for recordings with exactly ONE superclass, -1 (not used) for all others."""
    return np.where(Y.sum(1) == 1, Y.argmax(1), -1)


def normal(Y):
    """Screening view: NORM and nothing else. A recording without any superclass is not normal."""
    return ((Y[:, 0] == 1) & (Y.sum(1) == 1)).astype(int)


def split(db):
    """Official folds: 1-8 training, 9 validation, 10 test. Stops if a patient is in more than one part."""
    f = db.strat_fold.to_numpy()
    if not np.isin(f, range(1, 11)).all() or db.patient_id.isna().any():
        raise ValueError("fold or patient number missing")
    parts = {"train": np.flatnonzero(f <= 8), "validation": np.flatnonzero(f == 9), "test": np.flatnonzero(f == 10)}
    people = [set(db.patient_id.to_numpy()[i]) for i in parts.values()]
    if people[0] & people[1] or people[0] & people[2] or people[1] & people[2]:
        raise ValueError("a patient appears in more than one part")
    return parts


def windows(x):
    """[..., 1000, leads] -> [..., 9, 200, leads]."""
    starts = range(0, x.shape[-2] - WINDOW + 1, STRIDE)
    return np.stack([x[..., s:s + WINDOW, :] for s in starts], axis=-3)


def usable(raw_windows):
    """Published limits for the SD of the raw signal, taken over the whole 12-lead segment. The same fixed limits apply to every partition."""
    sd = raw_windows.reshape(*raw_windows.shape[:-2], -1).std(-1)
    return (sd >= LOW) & (sd <= HIGH)


def usable_windows(raw):
    """`usable` for [recordings, windows, samples, leads]. Stops if a recording has no usable window: none may be dropped."""
    keep = usable(raw)
    lost = np.flatnonzero(~keep.any(1))
    if len(lost):
        raise ValueError(f"{len(lost)} recording(s) have no usable window, first at row {lost[0]}; no recording may be dropped")
    return keep


def bandpass(x):
    """Fourth-order Butterworth, 0.5-40 Hz, forwards and backwards over the full recording. x in mV."""
    return sosfiltfilt(BAND, x, axis=-2)


def network_inputs(filtered, rng=None):
    """(standardised windows, lead features) from filtered windows in mV.

    Order: noise (training only, when `rng` is given) -> mean and SD per lead -> z-score per lead and window.
    The mean and SD must be taken BEFORE the z-score. Afterwards they are 0 and 1 for every lead of every patient, and
    the lead graph would receive no information.
    """
    if rng is not None:
        filtered = filtered + rng.normal(0, NOISE, filtered.shape)
    mean, sd = filtered.mean(-2), filtered.std(-2)
    z = (filtered - mean[..., None, :]) / np.where(sd > 1e-6, sd, 1)[..., None, :]      # a flat lead becomes zeros
    return z.astype(np.float32), np.stack([mean, sd], -1).astype(np.float32)


class LeadScaler:
    """One centre and one scale for the means, one of each for the SDs, from TRAINING windows. Differences between leads are kept."""

    def fit(self, features):
        f = features.reshape(-1, 2).astype(float)
        self.centre_, self.scale_ = f.mean(0), f.std(0)
        if not (self.scale_ > 1e-6).all():
            raise ValueError("lead features are constant: the graph would receive no information")
        return self

    def transform(self, features):
        return ((features - self.centre_) / self.scale_).astype(np.float32)


def per_recording(prob, recording):
    """Mean of the window probabilities of each recording: the unit of evaluation is the recording, not the window."""
    ids, where = np.unique(recording, return_inverse=True)
    total = np.zeros((len(ids), prob.shape[1]))
    np.add.at(total, where, prob)
    return ids, total / np.bincount(where)[:, None]
