"""Signal conditioning and a Pan-Tompkins style QRS detector, written from the
1985 paper (Pan & Tompkins, IEEE TBME 32(3)). No third-party detector is used."""
from __future__ import annotations

import numpy as np
from scipy.ndimage import median_filter
from scipy.signal import butter, filtfilt, find_peaks


def clean_ecg(sig: np.ndarray, fs: float, band=(0.5, 40.0), med_ms=(200, 600)) -> np.ndarray:
    """Remove baseline wander (two cascaded median filters) and out-of-band noise."""
    k1 = int(med_ms[0] / 1000 * fs) | 1
    k2 = int(med_ms[1] / 1000 * fs) | 1
    baseline = median_filter(median_filter(sig, k1, mode="nearest"), k2, mode="nearest")
    b, a = butter(2, band, btype="band", fs=fs)
    return filtfilt(b, a, sig - baseline)


def detect_qrs(sig: np.ndarray, fs: float, band=(5.0, 15.0), integration_ms=150,
               refractory_ms=200, searchback_rr_factor=1.66, clean=None) -> np.ndarray:
    """Return R-peak sample indices."""
    b, a = butter(2, band, btype="band", fs=fs)
    x = filtfilt(b, a, sig)
    d = np.gradient(x)
    w = max(1, int(integration_ms / 1000 * fs))
    mwi = np.convolve(d * d, np.ones(w) / w, mode="same")
    refractory = int(refractory_ms / 1000 * fs)
    cands, _ = find_peaks(mwi, distance=refractory)

    init = mwi[: int(2 * fs)]
    spki, npki = 0.25 * init.max(), 0.5 * init.mean()
    beats: list[int] = []
    slopes: list[float] = []
    rr_hist: list[int] = []
    t_wave_ms = int(0.36 * fs)
    half_w = w // 2

    def slope_at(p):
        lo, hi = max(0, p - half_w), min(len(d), p + half_w)
        return np.abs(d[lo:hi]).max()

    for p in cands:
        v = mwi[p]
        thr1 = npki + 0.25 * (spki - npki)
        if v <= thr1:
            npki = 0.125 * v + 0.875 * npki
            continue
        if beats and p - beats[-1] < t_wave_ms and slope_at(p) < 0.5 * slopes[-1]:
            npki = 0.125 * v + 0.875 * npki          # likely a T wave
            continue
        # search back for a missed beat if this RR is unusually long
        if beats and len(rr_hist) >= 2:
            rr_avg = np.mean(rr_hist[-8:])
            if p - beats[-1] > searchback_rr_factor * rr_avg:
                lo, hi = beats[-1] + refractory, p - refractory
                inner = cands[(cands > lo) & (cands < hi)]
                if len(inner):
                    q = inner[np.argmax(mwi[inner])]
                    if mwi[q] > 0.5 * thr1:
                        spki = 0.25 * mwi[q] + 0.75 * spki
                        rr_hist.append(q - beats[-1])
                        beats.append(int(q)); slopes.append(slope_at(q))
        spki = 0.125 * v + 0.875 * spki
        if beats:
            rr_hist.append(p - beats[-1])
        beats.append(int(p)); slopes.append(slope_at(p))

    # move each detection onto the largest deflection of the cleaned ECG
    y = clean if clean is not None else sig
    win = int(0.1 * fs)
    out = []
    for p in beats:
        lo, hi = max(0, p - win), min(len(y), p + win)
        out.append(lo + int(np.argmax(np.abs(y[lo:hi]))))
    out = np.unique(np.asarray(out, dtype=int))
    if len(out) > 1:   # drop duplicates that collapsed inside the refractory period
        keep = np.concatenate([[True], np.diff(out) > refractory])
        out = out[keep]
    return out


def match_beats(ref: np.ndarray, det: np.ndarray, tol: int) -> tuple[np.ndarray, np.ndarray]:
    """Greedy one-to-one matching inside +/- tol samples.
    Returns (ref_index_for_each_detection or -1, matched flag per reference beat)."""
    det_to_ref = np.full(len(det), -1, dtype=int)
    ref_used = np.zeros(len(ref), dtype=bool)
    j = 0
    for i, p in enumerate(det):
        while j < len(ref) and ref[j] < p - tol:
            j += 1
        best, best_dist = -1, tol + 1
        for k in (j, j + 1):
            if k < len(ref) and not ref_used[k] and abs(ref[k] - p) < best_dist:
                best, best_dist = k, abs(ref[k] - p)
        if best >= 0:
            det_to_ref[i] = best
            ref_used[best] = True
    return det_to_ref, ref_used
