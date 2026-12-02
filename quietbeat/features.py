"""Per-beat features. Everything except post-RR uses only the past, so a
bedside version would flag a beat about one heartbeat after it happens."""
from __future__ import annotations

import numpy as np

RR_FEATURES = ["pre_rr", "post_rr", "local_rr", "avg_rr", "pre_over_local",
               "post_over_pre", "pre_over_avg", "local_over_avg", "pre_minus_local",
               "pre_over_median30", "post_over_local"]
SHAPE_FEATURES = ["r_amp", "qrs_width_ms", "qrs_area", "pos_neg_ratio",
                  "tmpl_corr", "tmpl_rms", "tmpl_maxdiff", "tmpl_corr_wide"]


def feature_names(cfg) -> list[str]:
    lo, hi = cfg["features"]["window_ms"]
    step = cfg["features"]["morph_step_ms"]
    morph = [f"m{t:+d}ms" for t in range(lo, hi + 1, step)]
    return RR_FEATURES + SHAPE_FEATURES + morph


def beat_features(clean: np.ndarray, beats: np.ndarray, fs: float, cfg) -> np.ndarray:
    fc = cfg["features"]
    n = len(beats)
    pad = int(0.5 * fs)
    y = np.pad(clean, pad, mode="edge")
    r = beats + pad

    # --- rhythm ----------------------------------------------------------
    rr = np.diff(beats) / fs
    med = float(np.median(rr)) if len(rr) else 0.8
    pre = np.concatenate([[med], rr])
    post = np.concatenate([rr, [med]])
    local = np.empty(n); avg = np.empty(n); med30 = np.empty(n)
    k = fc["local_rr_beats"]
    t = beats / fs
    csum = np.concatenate([[0.0], np.cumsum(pre)])
    j0 = 0
    for i in range(n):
        lo = max(0, i - k)
        local[i] = pre[lo:i].mean() if i > 0 else med
        med30[i] = np.median(pre[max(0, i - 30):i]) if i > 0 else med
        while t[i] - t[j0] > fc["avg_rr_seconds"]:
            j0 += 1
        avg[i] = (csum[i] - csum[j0]) / (i - j0) if i > j0 else med
    rr_feats = np.column_stack([pre, post, local, avg, pre / local, post / pre,
                                pre / avg, local / avg, pre - local, pre / med30,
                                post / local])

    # --- morphology ------------------------------------------------------
    lo_ms, hi_ms = fc["window_ms"]
    offs = (np.arange(lo_ms, hi_ms + 1, fc["morph_step_ms"]) / 1000 * fs).astype(int)
    q = int(0.1 * fs)
    qrs_offs = np.arange(-q, q + 1)
    wide_offs = np.arange(int(-0.25 * fs), int(0.45 * fs) + 1, 3)
    morph = y[r[:, None] + offs[None, :]]
    qrs = y[r[:, None] + qrs_offs[None, :]]
    wide = y[r[:, None] + wide_offs[None, :]]

    # causal amplitude scale: running median |R| of the previous 50 beats
    ramp = np.abs(y[r])
    scale = np.empty(n)
    for i in range(n):
        past = ramp[max(0, i - 50):i] if i > 0 else ramp[:1]
        scale[i] = max(np.median(past), 1e-3)
    morph = morph / scale[:, None]
    qrs_n = qrs / scale[:, None]
    wide_n = wide / scale[:, None]

    grad = np.gradient(qrs, axis=1)
    g = np.abs(grad)
    above = g > 0.2 * g.max(axis=1, keepdims=True)
    first = above.argmax(axis=1)
    last = above.shape[1] - 1 - above[:, ::-1].argmax(axis=1)
    width_ms = (last - first) / fs * 1000
    mid = qrs_n[:, q - int(0.06 * fs): q + int(0.06 * fs)]
    area = np.abs(mid).mean(axis=1)
    pos_neg = (np.clip(qrs_n.max(axis=1), 0, None) + 1e-3) / (np.abs(np.clip(qrs_n.min(axis=1), None, 0)) + 1e-3)

    # patient-adaptive template: median of the previous 30 beats
    m = fc["template_beats"]
    corr = np.ones(n); rms = np.zeros(n); maxd = np.zeros(n); corr_w = np.ones(n)
    for i in range(1, n):
        tq = np.median(qrs_n[max(0, i - m):i], axis=0)
        tw = np.median(wide_n[max(0, i - m):i], axis=0)
        a, b = qrs_n[i] - qrs_n[i].mean(), tq - tq.mean()
        corr[i] = (a @ b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9)
        diff = qrs_n[i] - tq
        rms[i] = np.sqrt(np.mean(diff ** 2))
        maxd[i] = np.abs(diff).max()
        a, b = wide_n[i] - wide_n[i].mean(), tw - tw.mean()
        corr_w[i] = (a @ b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9)

    shape = np.column_stack([ramp / scale, width_ms, area, np.log(pos_neg),
                             corr, rms, maxd, corr_w])
    X = np.column_stack([rr_feats, shape, morph]).astype(np.float32)
    return np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
