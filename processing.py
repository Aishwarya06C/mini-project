"""Data preprocessing: clean tasks, extract deadlines, assign workload scores."""
from __future__ import annotations

import pandas as pd

TASK_TYPES = ["Assignment", "Lab Record", "Review", "Project", "Exam Prep", "Presentation", "Quiz"]
PRIORITIES = ["Low", "Medium", "High"]

# Heavier task types are mentally costlier per hour of effort.
TYPE_WEIGHT = {
    "Assignment": 1.0,
    "Lab Record": 1.1,
    "Review": 0.8,
    "Project": 1.3,
    "Exam Prep": 1.4,
    "Presentation": 1.0,
    "Quiz": 0.7,
}
PRIORITY_SCORE = {"Low": 1, "Medium": 2, "High": 3}


def clean_tasks(df: pd.DataFrame, today) -> pd.DataFrame:
    """Return a cleaned copy with derived columns:
    priority_score, type_weight, days_left, workload_score, overdue.
    """
    out = df.copy()
    derived = ["priority_score", "type_weight", "days_left", "workload_score", "overdue"]
    if out.empty:
        for c in derived:
            out[c] = pd.Series(dtype=bool if c == "overdue" else float)
        return out

    out["deadline"] = pd.to_datetime(out["deadline"], errors="coerce").dt.normalize()
    out = out.dropna(subset=["deadline"])

    out["subject"] = out["subject"].astype(str).str.strip().replace("", "General")
    out["title"] = out["title"].astype(str).str.strip()
    out["task_type"] = out["task_type"].where(out["task_type"].isin(TYPE_WEIGHT), "Assignment")
    out["effort_hours"] = pd.to_numeric(out["effort_hours"], errors="coerce").fillna(1.0).clip(lower=0.5)
    out["priority"] = out["priority"].where(out["priority"].isin(PRIORITY_SCORE), "Medium")

    out["priority_score"] = out["priority"].map(PRIORITY_SCORE)
    out["type_weight"] = out["task_type"].map(TYPE_WEIGHT)
    out["days_left"] = (out["deadline"] - pd.Timestamp(today).normalize()).dt.days
    out["workload_score"] = (
        out["effort_hours"] * out["type_weight"] * (0.6 + 0.2 * out["priority_score"])
    ).round(2)
    out["overdue"] = out["days_left"] < 0
    return out.sort_values(["deadline", "priority_score"], ascending=[True, False]).reset_index(drop=True)
