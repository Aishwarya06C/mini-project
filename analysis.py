"""Workload analysis & clash detection."""
from __future__ import annotations

import numpy as np
import pandas as pd


def capacity_series(index: pd.DatetimeIndex, weekday_cap: float, weekend_cap: float) -> pd.Series:
    caps = np.where(index.dayofweek >= 5, weekend_cap, weekday_cap)
    return pd.Series(caps, index=index, dtype=float)


def daily_load(df: pd.DataFrame, grid_start: pd.Timestamp, n_days: int,
               start: pd.Timestamp, window: int = 5) -> pd.Series:
    """Expected hours per day if the student works in the last `window` days
    before each deadline (the typical 'last-minute' behaviour that causes clashes)."""
    idx = pd.date_range(grid_start, periods=n_days)
    load = pd.Series(0.0, index=idx)
    for r in df.itertuples():
        if r.deadline < start:
            continue
        span_start = max(start, r.deadline - pd.Timedelta(days=window - 1))
        span = pd.date_range(span_start, r.deadline)
        share = r.effort_hours / len(span)
        for d in span:
            if d in load.index:
                load.loc[d] += share
    return load


def heatmap_matrix(load: pd.Series) -> np.ndarray:
    """7 x weeks matrix (rows Mon..Sun). `load` must start on a Monday and be a multiple of 7 days."""
    weeks = len(load) // 7
    return load.values[: weeks * 7].reshape(weeks, 7).T


def detect_clashes(df: pd.DataFrame, load: pd.Series, caps: pd.Series, window: int = 5) -> list[dict]:
    """Return alert dicts: heavy-workload days and deadline pile-ups."""
    alerts: list[dict] = []

    for day, hours in load.items():
        cap = max(caps.loc[day], 0.5)
        if hours > cap + 1e-9:
            ratio = hours / cap
            due = df[(df["deadline"] >= day) & (df["deadline"] <= day + pd.Timedelta(days=window - 1))]
            names = ", ".join(due["title"].head(4))
            alerts.append({
                "date": day,
                "severity": "High" if ratio >= 1.5 else "Medium",
                "title": f"Heavy workload on {day:%a %d %b}",
                "detail": f"{hours:.1f}h expected vs {cap:.1f}h comfortable limit. Competing: {names}",
            })

    if not df.empty:
        for day, grp in df.groupby("deadline"):
            if len(grp) >= 2:
                alerts.append({
                    "date": day,
                    "severity": "High" if len(grp) >= 3 else "Medium",
                    "title": f"{len(grp)} deadlines on {day:%a %d %b}",
                    "detail": ", ".join(grp["title"]),
                })

    alerts.sort(key=lambda a: (a["date"], a["severity"] != "High"))
    return alerts


def weekly_summary(df: pd.DataFrame, load: pd.Series, caps: pd.Series) -> pd.DataFrame:
    """Per-week hours, peak day, deadlines and status."""
    week_start = load.index - pd.to_timedelta(load.index.dayofweek, unit="D")
    rows = []
    for i, (ws, grp) in enumerate(load.groupby(week_start), start=1):
        cap_grp = caps.loc[grp.index]
        over_days = int((grp > cap_grp + 1e-9).sum())
        n_due = int(((df["deadline"] >= ws) & (df["deadline"] < ws + pd.Timedelta(days=7))).sum()) if not df.empty else 0
        peak_ratio = float((grp / cap_grp.clip(lower=0.5)).max())
        status = "High workload" if peak_ratio >= 1.5 else "Busy" if over_days else "OK"
        rows.append({
            "Week": f"Week {i}",
            "Starts": ws.strftime("%d %b"),
            "Total hours": round(float(grp.sum()), 1),
            "Peak day (h)": round(float(grp.max()), 1),
            "Deadlines": n_due,
            "Status": status,
        })
    return pd.DataFrame(rows)


def generate_insights(df: pd.DataFrame, load: pd.Series, caps: pd.Series,
                      weekly: pd.DataFrame, alerts: list[dict]) -> list[str]:
    """Plain-English findings for the dashboard (the 'data intelligence' layer)."""
    if df.empty:
        return ["Add tasks to see insights."]
    msgs: list[str] = []

    busiest = weekly.loc[weekly["Total hours"].idxmax()]
    msgs.append(f"Your busiest week is **{busiest['Week']}** (starting {busiest['Starts']}) "
                f"with {busiest['Total hours']}h of expected work.")

    peak_day = load.idxmax()
    msgs.append(f"The single heaviest day is **{peak_day:%A %d %b}** at {load.max():.1f}h "
                f"(your comfortable limit that day is {caps.loc[peak_day]:.1f}h).")

    over = int((load > caps + 1e-9).sum())
    msgs.append(f"**{over} day(s)** are expected to exceed your capacity." if over
                else "No day is expected to exceed your capacity.")

    pileups = sum(1 for a in alerts if "deadlines on" in a["title"])
    if pileups:
        msgs.append(f"**{pileups} deadline pile-up(s)**: multiple tasks fall due on the same day.")

    by_subject = df.groupby("subject")["effort_hours"].sum().sort_values(ascending=False)
    share = by_subject.iloc[0] / by_subject.sum() * 100
    msgs.append(f"**{by_subject.index[0]}** takes {share:.0f}% of your total effort "
                f"({by_subject.iloc[0]:g}h of {by_subject.sum():g}h).")

    if "risk" in df.columns:
        high = int((df["risk"] == "High").sum())
        msgs.append(f"**{high} of {len(df)} tasks ({high / len(df) * 100:.0f}%)** are predicted High risk.")

    nxt = df.sort_values("deadline").iloc[0]
    msgs.append(f"Next deadline: **{nxt['title']}** in {int(nxt['days_left'])} day(s).")
    return msgs


def completion_trends(done: pd.DataFrame) -> dict:
    """Trend analytics from finished tasks: weekly throughput and on-time rate."""
    done = done.dropna(subset=["completed_on", "deadline"])
    if done.empty:
        return {}
    d = done.copy()
    d["on_time"] = d["completed_on"] <= d["deadline"]
    d["days_early"] = (d["deadline"] - d["completed_on"]).dt.days
    week = d["completed_on"] - pd.to_timedelta(d["completed_on"].dt.dayofweek, unit="D")
    weekly = (d.assign(week=week.dt.normalize())
                .groupby("week")
                .agg(completed=("id", "count"), hours=("effort_hours", "sum"))
                .reset_index())
    return {
        "weekly": weekly,
        "on_time_rate": float(d["on_time"].mean() * 100),
        "avg_days_early": float(d["days_early"].mean()),
        "total": int(len(d)),
        "hours": float(d["effort_hours"].sum()),
    }
