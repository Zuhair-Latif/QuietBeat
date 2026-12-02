"""Three models, from simplest to strongest, so the gain of each step is visible."""
from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .features import feature_names


class RuleBaseline:
    """A hand-written heuristic of the kind a basic monitor uses: a beat that
    looks unlike the patient's recent beats and is wide is ventricular; a beat
    that is early but looks normal is supraventricular. Outputs pseudo
    probabilities so it can be swept like the other models."""

    def __init__(self, cfg):
        names = feature_names(cfg)
        self.i_corr = names.index("tmpl_corr")
        self.i_width = names.index("qrs_width_ms")
        self.i_prem = names.index("pre_over_local")

    def fit(self, X, y):
        return self

    def predict_proba(self, X):
        corr, width, prem = X[:, self.i_corr], X[:, self.i_width], X[:, self.i_prem]
        v = np.clip((0.95 - corr) / 0.35, 0, 1) * np.clip((width - 60) / 80, 0, 1)
        s = np.clip((0.95 - prem) / 0.3, 0, 1) * np.clip((corr - 0.6) / 0.35, 0, 1)
        n = np.clip(1 - v - s, 0, 1)
        p = np.column_stack([n, s, v]) + 1e-6
        return p / p.sum(axis=1, keepdims=True)


S_FEATURES = ["pre_over_local", "pre_over_median30", "post_over_pre", "pre_minus_local",
              "pre_over_avg", "post_over_local", "tmpl_corr", "tmpl_corr_wide",
              "tmpl_rms", "qrs_width_ms"]


class QuietBeat:
    """Two stages. Ventricular: gradient boosting on all features.
    Supraventricular: a smaller, more regularised booster on rhythm and
    template features only. The S stage was chosen by grouped cross-validation
    on training patients (scripts/select_s_model.py), because the full model
    overfits the few training patients that have many S beats."""

    def __init__(self, cfg, seed):
        m = cfg["model"]
        self.full = HistGradientBoostingClassifier(
            max_iter=m["max_iter"], learning_rate=m["learning_rate"],
            max_leaf_nodes=m["max_leaf_nodes"], l2_regularization=m["l2_regularization"],
            class_weight="balanced", max_features=0.8, early_stopping=False, random_state=seed)
        s = cfg["model"]["s_stage"]
        self.small = HistGradientBoostingClassifier(
            max_iter=s["max_iter"], learning_rate=s["learning_rate"],
            max_leaf_nodes=s["max_leaf_nodes"], min_samples_leaf=s["min_samples_leaf"],
            l2_regularization=s["l2_regularization"], class_weight="balanced",
            early_stopping=s["early_stopping"], validation_fraction=0.1,
            n_iter_no_change=10, random_state=seed)
        names = feature_names(cfg)
        self.cols = [names.index(n) for n in S_FEATURES]

    def fit(self, X, y):
        self.full.fit(X, y)
        self.small.fit(X[:, self.cols], y)
        return self

    def predict_proba(self, X):
        pv = self.full.predict_proba(X)[:, 2]
        ps = self.small.predict_proba(X[:, self.cols])[:, 1]
        pn = np.clip(1 - np.maximum(pv, ps), 0, 1)
        return np.column_stack([pn, ps, pv])


def make_model(kind: str, cfg, seed: int):
    if kind == "rule":
        return RuleBaseline(cfg)
    if kind == "logreg":
        return make_pipeline(StandardScaler(), LogisticRegression(
            C=0.5, class_weight="balanced", max_iter=3000, random_state=seed))
    if kind == "gbm":
        return QuietBeat(cfg, seed)
    raise ValueError(kind)


def decide(proba: np.ndarray, t_v: float, t_s: float) -> np.ndarray:
    """0 = N, 1 = S, 2 = V. Ventricular is checked first: it is the more urgent call."""
    pred = np.zeros(len(proba), dtype=int)
    pred[proba[:, 1] >= t_s] = 1
    pred[proba[:, 2] >= t_v] = 2
    return pred
