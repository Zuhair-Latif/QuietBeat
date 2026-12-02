"""Run the whole study: detect beats, build features, train on DS1, choose
thresholds on DS1 only, score once on held-out DS2 patients, write results/.

    python -m quietbeat.run              # full run (about 3 minutes on a laptop)
    python -m quietbeat.run --no-demo    # skip exporting the web demo data
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import yaml
from sklearn.model_selection import GroupKFold

from .data import CLASS_INDEX, load_record, verify_checksums
from .evaluate import bootstrap_ci, record_counts, summarise
from .features import beat_features
from .models import decide, make_model
from .qrs import clean_ecg, detect_qrs, match_beats

ROOT = Path(__file__).resolve().parent.parent
MODELS = ["rule", "logreg", "gbm"]
GRID = np.unique(np.round(np.concatenate([np.linspace(0.001, 0.01, 10), np.linspace(0.01, 0.99, 99)]), 3))


def process_record(cfg, name):
    """Detect beats, label each detection from the reference annotations, and compute features."""
    d = cfg["data"]
    rec = load_record(ROOT / d["dir"], name, d["lead"])
    clean = clean_ecg(rec.signal, rec.fs, cfg["preprocess"]["bandpass_hz"],
                      cfg["preprocess"]["baseline_median_ms"])
    q = cfg["qrs"]
    det = detect_qrs(rec.signal, rec.fs, q["band_hz"], q["integration_ms"],
                     q["refractory_ms"], q["searchback_rr_factor"], clean=clean)
    tol = int(q["match_tolerance_ms"] / 1000 * rec.fs)
    d2r, used = match_beats(rec.ann_samples, det, tol)
    det_lab = np.where(d2r >= 0, rec.ann_classes[np.clip(d2r, 0, None)], "X")
    X = beat_features(clean, det, rec.fs, cfg)
    return {
        "name": rec.name, "fs": rec.fs, "hours": rec.hours, "clean": clean,
        "det": det, "det_lab": det_lab.astype("<U1"), "X": X,
        "missed_s": rec.ann_samples[~used], "missed_lab": rec.ann_classes[~used],
        "n_ref": len(rec.ann_samples),
    }


def pick_thresholds(y, proba, cfg):
    op = cfg["operating_point"]
    v_true, s_true = y == 2, y == 1
    t_v = GRID[0]
    for t in GRID:
        if (proba[v_true, 2] >= t).mean() >= op["veb_target_sensitivity"]:
            t_v = t
    # S: the threshold with the best F1 on out-of-fold training predictions
    best_f1, t_s = -1.0, GRID[-1]
    for t in GRID:
        pred = decide(proba, t_v, t)
        tp = np.sum(s_true & (pred == 1)); fp = np.sum(~s_true & (pred == 1)); fn = np.sum(s_true & (pred != 1))
        f1 = 2 * tp / (2 * tp + fp + fn) if tp else 0.0
        if f1 > best_f1:
            best_f1, t_s = f1, t
    return float(t_v), float(t_s)


def score(recs, probas, t_v, t_s, cfg):
    per = {"V": [], "S": []}
    for r, p in zip(recs, probas):
        pred = decide(p, t_v, t_s)
        for cls in ("V", "S"):
            per[cls].append(record_counts(r["det"], r["det_lab"], pred, r["missed_s"],
                                          r["missed_lab"], r["fs"], r["hours"], cls,
                                          cfg["alerts"]["merge_seconds"]))
    return per


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "config.yaml"))
    ap.add_argument("--no-demo", action="store_true")
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    seed = cfg["seed"]
    np.random.seed(seed)
    out = ROOT / "results"
    (out / "figures").mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    bad = verify_checksums(ROOT / cfg["data"]["dir"], ROOT / "data" / "SHA256SUMS.txt")
    if bad:
        raise SystemExit(f"Checksum mismatch or missing files: {bad[:6]}... run scripts/download_data.py")
    print("data: all files match PhysioNet SHA-256 checksums")

    train = [process_record(cfg, n) for n in cfg["data"]["train_records"]]
    test = [process_record(cfg, n) for n in cfg["data"]["test_records"]]
    print(f"features done in {time.time() - t0:.0f}s")

    # training matrix: detections that matched an N, S or V reference beat
    def xy(recs):
        Xs, ys, gs = [], [], []
        for i, r in enumerate(recs):
            m = np.isin(r["det_lab"], ["N", "S", "V"])
            Xs.append(r["X"][m]); ys.append([CLASS_INDEX[c] for c in r["det_lab"][m]])
            gs.append(np.full(m.sum(), i))
        return np.vstack(Xs), np.concatenate(ys), np.concatenate(gs)

    X_tr, y_tr, g_tr = xy(train)
    print(f"train beats: {len(y_tr)}  (N {np.sum(y_tr==0)}, S {np.sum(y_tr==1)}, V {np.sum(y_tr==2)})")

    results = {"config": cfg, "models": {}}
    test_probas = {}
    gkf = GroupKFold(n_splits=cfg["model"]["cv_folds"])
    for kind in MODELS:
        oof = np.zeros((len(y_tr), 3))
        for tr_i, va_i in gkf.split(X_tr, y_tr, g_tr):
            m = make_model(kind, cfg, seed).fit(X_tr[tr_i], y_tr[tr_i])
            oof[va_i] = m.predict_proba(X_tr[va_i])
        t_v, t_s = pick_thresholds(y_tr, oof, cfg)
        model = make_model(kind, cfg, seed).fit(X_tr, y_tr)
        probas = [model.predict_proba(r["X"]) for r in test]
        test_probas[kind] = probas
        per = score(test, probas, t_v, t_s, cfg)
        res = {"thresholds": {"V": t_v, "S": t_s}}
        for cls in ("V", "S"):
            res[cls] = summarise(per[cls])
            res[cls]["ci95"] = bootstrap_ci(per[cls], cfg["evaluation"]["bootstrap_resamples"], seed)
        res["per_record"] = per
        results["models"][kind] = res
        print(f"{kind:7s} tV={t_v:.3f} tS={t_s:.3f} | VEB Se {res['V']['sensitivity']:.3f} "
              f"PPV {res['V']['ppv']:.3f} FA/h {res['V']['false_alerts_per_hour']:.2f} | "
              f"SVEB Se {res['S']['sensitivity']:.3f} PPV {res['S']['ppv']:.3f} "
              f"FA/h {res['S']['false_alerts_per_hour']:.2f}")

    # seed variance for the main model (thresholds kept from the main seed)
    gb = results["models"]["gbm"]
    seed_rows = []
    for s in [seed] + cfg["extra_seeds"]:
        m = make_model("gbm", cfg, s).fit(X_tr, y_tr)
        per = score(test, [m.predict_proba(r["X"]) for r in test],
                    gb["thresholds"]["V"], gb["thresholds"]["S"], cfg)
        sv, ss = summarise(per["V"]), summarise(per["S"])
        seed_rows.append({"seed": s, "veb_se": sv["sensitivity"], "veb_ppv": sv["ppv"],
                          "sveb_se": ss["sensitivity"], "sveb_ppv": ss["ppv"]})
    results["seed_variance"] = seed_rows

    # QRS detector on held-out records
    tp = sum(int(np.sum(r["det_lab"] != "X")) for r in test)
    fp = sum(int(np.sum(r["det_lab"] == "X")) for r in test)
    fn = sum(len(r["missed_s"]) for r in test)
    results["qrs_detector_test"] = {"sensitivity": tp / (tp + fn), "ppv": tp / (tp + fp),
                                    "missed": fn, "false": fp, "reference_beats": tp + fn}
    results["test_hours"] = sum(r["hours"] for r in test)

    # trade-off curves on DS2 (for display only; thresholds were fixed on DS1)
    curves = {}
    for kind in MODELS:
        rows = []
        for t in GRID:
            per = score(test, test_probas[kind], float(t), 1.01, cfg)["V"]
            s = summarise(per)
            rows.append([float(t), s["sensitivity"], s["ppv"], s["false_alerts_per_hour"]])
        curves[kind] = rows
    results["veb_curves"] = curves

    # confusion matrix for the main model at its operating point
    cm = np.zeros((5, 3), dtype=int)   # rows: N S V false-detection missed ; cols: pred N S V
    row = {"N": 0, "S": 1, "V": 2, "X": 3}
    for r, p in zip(test, test_probas["gbm"]):
        pred = decide(p, gb["thresholds"]["V"], gb["thresholds"]["S"])
        for lab, pr in zip(r["det_lab"], pred):
            if lab in row:
                cm[row[lab], pr] += 1
        for lab in r["missed_lab"]:
            if lab in ("N", "S", "V"):
                cm[4, CLASS_INDEX[lab]] += 1
    results["confusion_gbm"] = {"rows": ["N", "S", "V", "false detection", "missed by detector (true class)"],
                                "cols": ["pred N", "pred S", "pred V"], "matrix": cm.tolist()}

    (out / "metrics.json").write_text(json.dumps(results, indent=2, default=float))
    write_per_record(out, test, results)
    from .report import write_report
    write_report(out, results)
    if not args.no_demo:
        from .export_demo import export
        export(ROOT / "docs" / "data", test, test_probas["gbm"], results)
    print(f"done in {time.time() - t0:.0f}s -> {out}")


def write_per_record(out, test, results):
    gb = results["models"]["gbm"]["per_record"]
    with open(out / "per_record.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["record", "hours", "veb_true", "veb_se", "veb_ppv", "veb_false_alerts_per_h",
                    "sveb_true", "sveb_se", "sveb_ppv", "sveb_false_alerts_per_h"])
        for r, cv, cs in zip(test, gb["V"], gb["S"]):
            def se(c): return c["tp"] / (c["tp"] + c["fn"]) if c["tp"] + c["fn"] else ""
            def pp(c): return c["tp"] / (c["tp"] + c["fp"]) if c["tp"] + c["fp"] else ""
            w.writerow([r["name"], round(r["hours"], 3), cv["tp"] + cv["fn"], se(cv), pp(cv),
                        cv["false_alerts"] / cv["hours"], cs["tp"] + cs["fn"], se(cs), pp(cs),
                        cs["false_alerts"] / cs["hours"]])


if __name__ == "__main__":
    main()
