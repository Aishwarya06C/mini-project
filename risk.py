"""Optional ML risk prediction (scikit-learn).

There is no real history on first run, so the model is bootstrapped on synthetic
'past patterns' generated from a pressure heuristic (effort vs time left, task
type, priority and how many other deadlines are nearby). Swap `_train_data()`
for real completion history to make it learn from you.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd

LABELS = ["Low", "Medium", "High"]
FEATURES = ["effort_hours", "days_left", "priority_score", "type_weight", "concurrent"]
LOW_T, HIGH_T = 1.3, 2.6


def _pressure(effort, days_left, prio, tw, conc):
    return effort * tw / (np.maximum(days_left, 0) + 1) + 0.25 * conc + 0.15 * prio


def _bucket(score) -> np.ndarray:
    return np.where(score < LOW_T, 0, np.where(score < HIGH_T, 1, 2))


def _train_data(n: int = 2000):
    rng = np.random.default_rng(42)
    effort = rng.uniform(0.5, 12, n)
    days_left = rng.integers(0, 26, n)
    prio = rng.integers(1, 4, n)
    tw = rng.choice([0.7, 0.8, 1.0, 1.1, 1.3, 1.4], n)
    conc = rng.integers(0, 6, n)
    score = _pressure(effort, days_left, prio, tw, conc) + rng.normal(0, 0.25, n)
    X = np.column_stack([effort, days_left, prio, tw, conc])
    return X, _bucket(score)


@lru_cache(maxsize=1)
def _model():
    try:
        from sklearn.ensemble import RandomForestClassifier
    except ImportError:
        return None
    X, y = _train_data()
    clf = RandomForestClassifier(n_estimators=120, max_depth=6, random_state=42)
    clf.fit(pd.DataFrame(X, columns=FEATURES), y)
    return clf


def _add_concurrency(df: pd.DataFrame) -> pd.Series:
    return pd.Series(
        [int((abs((df["deadline"] - d).dt.days) <= 3).sum()) - 1 for d in df["deadline"]],
        index=df.index,
    )


def predict_risk(df: pd.DataFrame, use_ml: bool = True) -> pd.DataFrame:
    """Add `risk` (Low/Medium/High) and `risk_pct` (probability-like 0-100) columns."""
    out = df.copy()
    if out.empty:
        out["risk"] = pd.Series(dtype=str)
        out["risk_pct"] = pd.Series(dtype=float)
        return out

    out["concurrent"] = _add_concurrency(out)
    feats = out[FEATURES].copy()
    feats["days_left"] = feats["days_left"].clip(0, 30)

    clf = _model() if use_ml else None
    if clf is not None:
        pred = clf.predict(feats)
        proba = clf.predict_proba(feats)
        classes = list(clf.classes_)
        high_p = proba[:, classes.index(2)] if 2 in classes else np.zeros(len(feats))
        out["risk"] = [LABELS[int(p)] for p in pred]
        out["risk_pct"] = (high_p * 100).round(0)
    else:
        score = _pressure(feats["effort_hours"], feats["days_left"], feats["priority_score"],
                          feats["type_weight"], feats["concurrent"])
        out["risk"] = [LABELS[int(b)] for b in _bucket(score.values)]
        out["risk_pct"] = (np.clip(score / (HIGH_T * 1.5), 0, 1) * 100).round(0)
    return out.drop(columns=["concurrent"])


@lru_cache(maxsize=1)
def evaluate_model():
    """Hold-out evaluation: accuracy, 5-fold CV, per-class metrics, confusion matrix, feature importance.
    NOTE: measured on the synthetic training distribution (see module docstring)."""
    try:
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
        from sklearn.model_selection import cross_val_score, train_test_split
    except ImportError:
        return None

    X, y = _train_data()
    Xdf = pd.DataFrame(X, columns=FEATURES)
    Xtr, Xte, ytr, yte = train_test_split(Xdf, y, test_size=0.25, random_state=42, stratify=y)
    clf = RandomForestClassifier(n_estimators=120, max_depth=6, random_state=42).fit(Xtr, ytr)
    pred = clf.predict(Xte)
    report = classification_report(yte, pred, labels=[0, 1, 2], target_names=LABELS,
                                   output_dict=True, zero_division=0)
    cv = cross_val_score(RandomForestClassifier(n_estimators=120, max_depth=6, random_state=42),
                         Xdf, y, cv=5).mean()
    return {
        "accuracy": float(accuracy_score(yte, pred)),
        "cv_accuracy": float(cv),
        "report": report,
        "confusion": confusion_matrix(yte, pred, labels=[0, 1, 2]),
        "importance": dict(zip(FEATURES, clf.feature_importances_)),
        "n_train": len(Xtr),
        "n_test": len(Xte),
    }
