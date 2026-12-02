"""End-to-end scoring in AAMI EC57 style, plus alert-level numbers in clinical
units (alerts per monitored hour). A reference ectopic beat the detector never
found counts as a miss; a false detection flagged as ectopic counts as a false
positive. Beats of class F (fusion) and Q (unclassifiable) are excluded, as
is common in inter-patient studies."""
from __future__ import annotations

import numpy as np

KEYS = ["tp", "fn", "fp", "alerts", "false_alerts", "episodes", "episodes_caught", "hours"]


def _clusters(times: np.ndarray, gap: float) -> list[np.ndarray]:
    if len(times) == 0:
        return []
    order = np.argsort(times)
    t = times[order]
    cuts = np.where(np.diff(t) > gap)[0] + 1
    return np.split(order, cuts)


def record_counts(det_s, det_lab, pred, missed_s, missed_lab, fs, hours, cls, merge_s):
    k = {"S": 1, "V": 2}[cls]
    valid = ~np.isin(det_lab, ["F", "Q"])
    flagged = valid & (pred == k)
    tp = int(np.sum((det_lab == cls) & (pred == k)))
    fn = int(np.sum((det_lab == cls) & (pred != k)) + np.sum(missed_lab == cls))
    fp = int(np.sum(flagged & (det_lab != cls)))

    groups = _clusters(det_s[flagged] / fs, merge_s)
    lab_f = det_lab[flagged]
    false_alerts = sum(1 for g in groups if not np.any(lab_f[g] == cls))

    # reference episodes: true ectopic beats (found or missed) close in time
    ref_s = np.concatenate([det_s[det_lab == cls], missed_s[missed_lab == cls]])
    caught = np.concatenate([pred[det_lab == cls] == k, np.zeros(np.sum(missed_lab == cls), bool)])
    eps = _clusters(ref_s / fs, merge_s)
    return {"tp": tp, "fn": fn, "fp": fp, "alerts": len(groups), "false_alerts": false_alerts,
            "episodes": len(eps), "episodes_caught": int(sum(caught[g].any() for g in eps)),
            "hours": hours}


def summarise(counts: list[dict]) -> dict:
    s = {k: sum(c[k] for c in counts) for k in KEYS}
    se = s["tp"] / (s["tp"] + s["fn"]) if s["tp"] + s["fn"] else float("nan")
    ppv = s["tp"] / (s["tp"] + s["fp"]) if s["tp"] + s["fp"] else float("nan")
    return {
        "sensitivity": se, "ppv": ppv,
        "f1": 2 * se * ppv / (se + ppv) if se + ppv else 0.0,
        "false_beats_per_hour": s["fp"] / s["hours"],
        "missed_beats_per_hour": s["fn"] / s["hours"],
        "alerts_per_hour": s["alerts"] / s["hours"],
        "false_alerts_per_hour": s["false_alerts"] / s["hours"],
        "episode_sensitivity": s["episodes_caught"] / s["episodes"] if s["episodes"] else float("nan"),
        **{f"n_{k}": s[k] for k in KEYS},
    }


def bootstrap_ci(counts: list[dict], n: int, seed: int, keys=("sensitivity", "ppv", "false_alerts_per_hour")):
    """95% CI by resampling whole patients (records), not beats: beats from one
    patient are not independent, so beat-level resampling would be too narrow."""
    rng = np.random.default_rng(seed)
    out = {k: [] for k in keys}
    for _ in range(n):
        idx = rng.integers(0, len(counts), len(counts))
        s = summarise([counts[i] for i in idx])
        for k in keys:
            out[k].append(s[k])
    return {k: [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))] for k, v in out.items()}
