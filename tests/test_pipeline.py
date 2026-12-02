"""Fast checks that need no dataset. Run: python -m pytest -q"""
import sys
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from quietbeat.evaluate import record_counts, summarise  # noqa: E402
from quietbeat.features import beat_features, feature_names  # noqa: E402
from quietbeat.models import decide  # noqa: E402
from quietbeat.qrs import clean_ecg, detect_qrs, match_beats  # noqa: E402

CFG = yaml.safe_load((Path(__file__).resolve().parent.parent / "config.yaml").read_text())
FS = 360.0


def synthetic_ecg(n_beats=120, rr=0.8, seed=0):
    """Gaussian 'QRS' spikes on a wandering baseline with noise."""
    rng = np.random.default_rng(seed)
    n = int((n_beats + 2) * rr * FS)
    t = np.arange(n) / FS
    sig = 0.3 * np.sin(2 * np.pi * 0.2 * t) + 0.02 * rng.standard_normal(n)
    beats = (np.arange(1, n_beats + 1) * rr * FS).astype(int)
    for b in beats:
        sig += 1.2 * np.exp(-0.5 * ((np.arange(n) - b) / (0.012 * FS)) ** 2)
    return sig, beats


def test_detector_finds_synthetic_beats():
    sig, beats = synthetic_ecg()
    clean = clean_ecg(sig, FS)
    det = detect_qrs(sig, FS, clean=clean)
    d2r, used = match_beats(beats, det, int(0.15 * FS))
    assert used.mean() > 0.97
    assert (d2r >= 0).mean() > 0.97


def test_match_is_one_to_one():
    ref = np.array([100, 400, 700])
    det = np.array([102, 110, 405, 1000])
    d2r, used = match_beats(ref, det, 20)
    assert list(d2r) == [0, -1, 1, -1]
    assert list(used) == [True, True, False]


def test_feature_shape():
    sig, _ = synthetic_ecg(60)
    clean = clean_ecg(sig, FS)
    det = detect_qrs(sig, FS, clean=clean)
    X = beat_features(clean, det, FS, CFG)
    assert X.shape == (len(det), len(feature_names(CFG)))
    assert np.isfinite(X).all()


def test_decide_prefers_ventricular():
    p = np.array([[0.1, 0.9, 0.9], [0.1, 0.9, 0.1], [0.9, 0.05, 0.05]])
    assert list(decide(p, 0.5, 0.5)) == [2, 1, 0]


def test_alert_counting():
    fs = 100.0
    det = np.array([100, 200, 5000, 9000])          # seconds 1, 2, 50, 90
    lab = np.array(["V", "N", "N", "V"])
    pred = np.array([2, 2, 2, 0])                   # flags at 1 s, 2 s (one alert), 50 s (false)
    c = record_counts(det, lab, pred, np.array([]), np.array([]), fs, 1.0, "V", 10)
    assert (c["tp"], c["fn"], c["fp"]) == (1, 1, 2)
    assert c["alerts"] == 2 and c["false_alerts"] == 1
    s = summarise([c])
    assert s["sensitivity"] == 0.5 and s["false_alerts_per_hour"] == 1.0
