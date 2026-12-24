"""PTB-XL labels, folds, windows and inputs. Artificial recordings only."""
import sys

import numpy as np
import pandas as pd
import pytest
import torch
import yaml

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from build_ptbxl import LEADS, main, read_record  # noqa: E402
from cvd.data import ptbxl as px  # noqa: E402
from cvd.models.gat_bilstm import PTBXLNet  # noqa: E402

MAP = pd.Series({"NORM": "NORM", "IMI": "MI", "AMI": "MI", "ISC_": "STTC", "LAFB": "CD", "LVH": "HYP"})
db = lambda codes, **k: pd.DataFrame({"scp_codes": [str(c) for c in codes], **k})


def ecg(n=4, seed=0):
    r = np.random.default_rng(seed)
    t = np.arange(1000) / 100
    return np.stack([np.stack([r.uniform(.1, 1) * np.sin(2 * np.pi * r.uniform(1, 9) * t + r.uniform(0, 6)) for _ in range(12)], 1) for _ in range(n)])


def test_all_diagnoses_are_kept_and_rhythm_codes_are_ignored():
    Y = px.superclasses(db([{"NORM": 100.}, {"IMI": 50., "AMI": 100., "LVH": 15.}, {"AFIB": 0.}, {"ISC_": 0., "LAFB": 100.}]), MAP)
    assert Y.tolist() == [[1, 0, 0, 0, 0], [0, 1, 0, 0, 1], [0, 0, 0, 0, 0], [0, 0, 1, 1, 0]]
    assert px.superclasses(db([{"ISC_": 0., "LAFB": 100.}]), MAP, min_likelihood=1).tolist() == [[0, 0, 0, 1, 0]]


def test_single_label_rule_never_chooses_between_diagnoses():
    Y = np.array([[1, 0, 0, 0, 0], [1, 1, 0, 0, 0], [0, 0, 0, 0, 0], [0, 0, 0, 0, 1]])
    assert px.single_label(Y).tolist() == [0, -1, -1, 4]
    assert px.normal(Y).tolist() == [1, 0, 0, 0]


def test_official_folds_and_patient_separation():
    d = db([{}] * 5, strat_fold=[1, 8, 9, 10, 10], patient_id=[1., 1., 2., 3., 3.])
    assert {k: v.tolist() for k, v in px.split(d).items()} == {"train": [0, 1], "validation": [2], "test": [3, 4]}
    for bad in ({"patient_id": [1., 1., 2., 1., 3.]}, {"patient_id": [1., 1., 2., 2., 3.]}):
        with pytest.raises(ValueError, match="more than one part"):
            px.split(d.assign(**bad))
    with pytest.raises(ValueError, match="missing"):
        px.split(d.assign(patient_id=[1., np.nan, 2., 3., 3.]))


def test_wrong_or_missing_tables_stop_the_run(tmp_path):
    with pytest.raises(FileNotFoundError):
        px.tables(tmp_path)
    for n in px.SHA256:
        (tmp_path / n).write_text("x\n")
    with pytest.raises(ValueError, match="not the file"):
        px.tables(tmp_path)


def test_windows_are_two_seconds_with_a_one_second_step():
    w = px.windows(np.arange(1000)[:, None] * np.ones(12))
    assert w.shape == (9, 200, 12) and w[:, 0, 0].tolist() == list(range(0, 900, 100)) and w[-1, -1, 0] == 999


def test_amplitude_limits_use_the_whole_segment():
    x = np.stack([ecg(1)[0, :200], ecg(1)[0, :200], ecg(1)[0, :200], np.zeros((200, 12))])
    x[1, :, 4] = 0                    # one quiet lead does not remove the window
    x[2] *= 50
    assert px.usable(x).tolist() == [True, True, False, False]


def test_run_stops_if_a_recording_loses_every_window():
    w = px.windows(ecg(3))
    w[1, :8] = 0                      # one usable window left: fine
    assert px.usable_windows(w).sum(1).tolist() == [9, 1, 9]
    w[1, 8] = 0
    with pytest.raises(ValueError, match="no usable window, first at row 1"):
        px.usable_windows(w)


def test_bandpass_removes_drift_and_keeps_the_signal():
    t = np.arange(1000)[:, None] / 100
    y = px.bandpass(np.sin(2 * np.pi * 10 * t) + 3 + np.sin(2 * np.pi * .1 * t))
    np.testing.assert_allclose(y[200:800], np.sin(2 * np.pi * 10 * t)[200:800], atol=.05)   # 3 + drift: 98% removed


def test_lead_features_carry_information_only_before_standardising():
    f = px.windows(px.bandpass(ecg(6)))
    z, before = px.network_inputs(f)
    assert before.shape == (6, 9, 12, 2) and z.shape == f.shape
    np.testing.assert_allclose(before, np.stack([f.mean(-2), f.std(-2)], -1), rtol=1e-5, atol=1e-7)
    assert before[..., 1].std() > .05
    after = np.stack([z.mean(-2), z.std(-2)], -1)                          # the order in the manuscript
    np.testing.assert_allclose(after, np.broadcast_to([0, 1], after.shape), atol=1e-5)
    m = PTBXLNet().eval()
    g = lambda s: m.spatial(torch.tensor(s.reshape(-1, 12, 2)[0], dtype=torch.float), torch.tensor([[0], [1]]))[0]
    assert torch.allclose(g(after), g(after)[0].expand(12, -1), atol=1e-4)   # every lead gets the same embedding: nothing to learn
    s = px.LeadScaler().fit(before).transform(before)
    assert not torch.allclose(g(s), g(s)[0].expand(12, -1), atol=1e-2)
    with pytest.raises(ValueError, match="constant"):
        px.LeadScaler().fit(np.broadcast_to([0., 1.], (5, 12, 2)))


def test_flat_lead_gives_zeros_and_noise_needs_a_generator():
    f = px.windows(px.bandpass(ecg(2)))
    f[..., 3] = 0
    z, s = px.network_inputs(f)
    assert np.isfinite(z).all() and (z[..., 3] == 0).all() and (s[..., 3, :] == 0).all()
    np.testing.assert_array_equal(px.network_inputs(f)[0], z)               # evaluation inputs never contain noise
    noisy = px.network_inputs(f, np.random.default_rng(0))[1]
    assert abs(noisy[..., 3, 1].mean() - .01) < .001


def test_scaler_depends_on_training_windows_only():
    f = px.network_inputs(px.windows(px.bandpass(ecg(8))))[1]
    a = px.LeadScaler().fit(f[:5])
    changed = f.copy()
    changed[5:] *= 100
    b = px.LeadScaler().fit(changed[:5])
    np.testing.assert_array_equal(a.transform(f[:5]), b.transform(changed[:5]))
    np.testing.assert_allclose(a.transform(f[:5]).reshape(-1, 2).std(0), 1, rtol=1e-4)


def test_recordings_not_windows_are_evaluated():
    ids, p = px.per_recording(np.array([[.2], [.4], [.9]]), np.array([7, 7, 3]))
    assert ids.tolist() == [3, 7]
    np.testing.assert_allclose(p, [[.9], [.3]])


def test_header_and_signal_must_agree():
    x = (ecg(1)[0] * 1000).astype("<i2")
    head = "00001_lr 12 100 1000\n" + "\n".join(f"00001_lr.dat 16 1000.0(0)/mV 16 0 {x[0, k]} {np.int16(x[:, k].sum() & 0xFFFF if x[:, k].sum() & 0x8000 == 0 else (x[:, k].sum() & 0xFFFF) - 65536)} 0 {l}" for k, l in enumerate(LEADS))
    np.testing.assert_array_equal(read_record(x.tobytes(), head.encode()), x)
    y = x.copy()
    y[500, 2] += 1
    for dat, h in ((y, head), (x, head.replace(" 100 1000", " 500 1000")), (x, head.replace(" V1", " V9"))):
        with pytest.raises(ValueError):
            read_record(dat.tobytes(), h.encode())
    with pytest.raises(SystemExit, match="outside"):
        main("none.zip", ROOT / "data")


def test_configuration_matches_the_code():
    c = yaml.safe_load(open(ROOT / "configs/ptbxl_manuscript.yaml"))
    p = c["preprocessing"]
    assert (p["window_seconds"] * px.RATE, p["stride_seconds"] * px.RATE, p["amplitude_limits_mv"], p["noise_mv"], c["dataset"]["version"]) == (px.WINDOW, px.STRIDE, [px.LOW, px.HIGH], px.NOISE, "1.0.3")
