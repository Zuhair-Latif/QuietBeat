"""How the supraventricular (S) stage was chosen. Uses ONLY the training
patients (DS1), with 5-fold cross-validation grouped by patient. The test
patients are never loaded. Writes results/s_model_selection.json.

    python scripts/select_s_model.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import yaml
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from quietbeat.data import CLASS_INDEX  # noqa: E402
from quietbeat.features import feature_names  # noqa: E402
from quietbeat.models import S_FEATURES, RuleBaseline  # noqa: E402
from quietbeat.run import process_record  # noqa: E402


def best_f1(score, truth):
    best = {"f1": 0.0}
    for t in np.unique(np.quantile(score, np.linspace(0.5, 0.9999, 400))):
        p = score >= t
        tp, fp, fn = np.sum(p & truth), np.sum(p & ~truth), np.sum(~p & truth)
        f1 = 2 * tp / (2 * tp + fp + fn) if tp else 0.0
        if f1 > best["f1"]:
            best = {"f1": float(f1), "threshold": float(t), "sensitivity": float(tp / (tp + fn)),
                    "ppv": float(tp / max(tp + fp, 1))}
    return best


def main():
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text())
    seed = cfg["seed"]
    train = [process_record(cfg, n) for n in cfg["data"]["train_records"]]
    Xs, ys, gs = [], [], []
    for i, r in enumerate(train):
        m = np.isin(r["det_lab"], ["N", "S", "V"])
        Xs.append(r["X"][m]); ys.append([CLASS_INDEX[c] for c in r["det_lab"][m]]); gs.append(np.full(m.sum(), i))
    X, y, g = np.vstack(Xs), np.concatenate(ys), np.concatenate(gs)
    names = feature_names(cfg)
    small = [names.index(n) for n in S_FEATURES]
    mc, sc = cfg["model"], cfg["model"]["s_stage"]
    candidates = {
        "full booster, all features": lambda: (HistGradientBoostingClassifier(
            max_iter=mc["max_iter"], learning_rate=mc["learning_rate"], max_leaf_nodes=mc["max_leaf_nodes"],
            l2_regularization=mc["l2_regularization"], class_weight="balanced", max_features=0.8,
            early_stopping=False, random_state=seed), None),
        "regularised booster, all features": lambda: (HistGradientBoostingClassifier(
            max_iter=200, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=200, l2_regularization=5,
            class_weight="balanced", max_features=0.5, early_stopping=False, random_state=seed), None),
        "small booster, rhythm + template features (chosen)": lambda: (HistGradientBoostingClassifier(
            max_iter=sc["max_iter"], learning_rate=sc["learning_rate"], max_leaf_nodes=sc["max_leaf_nodes"],
            min_samples_leaf=sc["min_samples_leaf"], l2_regularization=sc["l2_regularization"],
            class_weight="balanced", early_stopping=sc["early_stopping"], validation_fraction=0.1,
            n_iter_no_change=10, random_state=seed), small),
    }
    s_true = y == 1
    out = {"rule baseline": best_f1(RuleBaseline(cfg).predict_proba(X)[:, 1], s_true)}
    for name, make in candidates.items():
        oof = np.zeros(len(y))
        for tr, va in GroupKFold(cfg["model"]["cv_folds"]).split(X, y, g):
            model, cols = make()
            cols = cols if cols is not None else slice(None)
            model.fit(X[tr][:, cols], y[tr])
            oof[va] = model.predict_proba(X[va][:, cols])[:, 1]
        out[name] = best_f1(oof, s_true)
    for k, v in out.items():
        print(f"{k:55s} F1 {v['f1']:.3f}  Se {v['sensitivity']:.3f}  PPV {v['ppv']:.3f}")
    (ROOT / "results" / "s_model_selection.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
