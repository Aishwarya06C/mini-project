"""Optimization engine (Google OR-Tools CP-SAT) with a greedy fallback.

Goal: split every task's effort into 30-minute slots across the days between
the planning start and its deadline so that
  1. nobody studies beyond their daily capacity (heavily penalised),
  2. the busiest day is as light as possible (workload balancing),
  3. high-priority work gets done earlier (no last-minute stress).
"""
from __future__ import annotations

import pandas as pd

UNITS = 2  # slots per hour (0.5h slots)
PLAN_COLUMNS = ["date", "task_id", "subject", "title", "deadline", "hours"]


def _cap(day: pd.Timestamp, wd_cap: float, we_cap: float) -> float:
    return we_cap if day.dayofweek >= 5 else wd_cap


def _empty() -> pd.DataFrame:
    return pd.DataFrame(columns=PLAN_COLUMNS)


def plan_daily_load(plan: pd.DataFrame) -> pd.Series:
    if plan.empty:
        return pd.Series(dtype=float)
    return plan.groupby("date")["hours"].sum()


def overflow_hours(plan: pd.DataFrame, wd_cap: float, we_cap: float) -> float:
    load = plan_daily_load(plan)
    return float(sum(max(0.0, h - _cap(d, wd_cap, we_cap)) for d, h in load.items()))


def optimize_plan(df: pd.DataFrame, start: pd.Timestamp, wd_cap: float, we_cap: float,
                  max_task_day: float = 3.0, time_limit: float = 8.0):
    """Return (plan_df, solver_name, overflow_hours)."""
    start = pd.Timestamp(start).normalize()
    tasks = df[df["deadline"] >= start].reset_index(drop=True)
    if tasks.empty:
        return _empty(), "No upcoming tasks", 0.0

    try:
        from ortools.sat.python import cp_model  # noqa: F401
    except ImportError:
        plan = _greedy(tasks, start, wd_cap, we_cap, max_task_day)
        return plan, "Greedy fallback (install ortools for optimal plans)", overflow_hours(plan, wd_cap, we_cap)

    plan = _cp_sat(tasks, start, wd_cap, we_cap, max_task_day, time_limit)
    if plan is None:
        plan = _greedy(tasks, start, wd_cap, we_cap, max_task_day)
        return plan, "Greedy fallback (solver found no solution)", overflow_hours(plan, wd_cap, we_cap)
    return plan, "Google OR-Tools CP-SAT", overflow_hours(plan, wd_cap, we_cap)


def _cp_sat(tasks, start, wd_cap, we_cap, max_task_day, time_limit):
    from ortools.sat.python import cp_model

    days = pd.date_range(start, tasks["deadline"].max())
    cap_units = {d: int(round(_cap(d, wd_cap, we_cap) * UNITS)) for d in days}

    model = cp_model.CpModel()
    x = {}
    by_day = {d: [] for d in days}
    early_cost = []
    total_units = 0

    for i, t in tasks.iterrows():
        window = pd.date_range(start, t["deadline"])
        need = max(1, int(round(t["effort_hours"] * UNITS)))
        total_units += need
        per_cap = max(int(max_task_day * UNITS), -(-need // len(window)))  # ceil div keeps it feasible
        for d in window:
            var = model.NewIntVar(0, per_cap, f"x_{i}_{d:%Y%m%d}")
            x[i, d] = var
            by_day[d].append(var)
            early_cost.append(int(t["priority_score"]) * (d - start).days * var)
        model.Add(sum(x[i, d] for d in window) == need)

    peak = model.NewIntVar(0, max(total_units, 1), "peak")
    overs = []
    for d, terms in by_day.items():
        if not terms:
            continue
        over = model.NewIntVar(0, max(total_units, 1), f"over_{d:%Y%m%d}")
        model.Add(sum(terms) <= cap_units[d] + over)
        model.Add(sum(terms) <= peak)
        overs.append(over)

    model.Minimize(1000 * sum(overs) + 50 * peak + sum(early_cost))

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = time_limit
    solver.parameters.num_workers = 4
    status = solver.Solve(model)
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return None

    rows = []
    for (i, d), var in x.items():
        v = solver.Value(var)
        if v > 0:
            t = tasks.loc[i]
            rows.append({"date": d, "task_id": t["id"], "subject": t["subject"], "title": t["title"],
                         "deadline": t["deadline"], "hours": v / UNITS})
    plan = pd.DataFrame(rows, columns=PLAN_COLUMNS)
    return plan.sort_values(["date", "deadline"]).reset_index(drop=True)


def _greedy(tasks, start, wd_cap, we_cap, max_task_day):
    """Level-loading greedy: place each 30-min slot on the least-loaded eligible day."""
    load: dict[pd.Timestamp, float] = {}
    rows = []
    ordered = tasks.sort_values(["deadline", "priority_score"], ascending=[True, False])
    for _, t in ordered.iterrows():
        window = list(pd.date_range(start, t["deadline"]))
        alloc = {d: 0.0 for d in window}
        remaining = float(t["effort_hours"])
        while remaining > 1e-9:
            step = min(0.5, remaining)
            cands = [d for d in window if alloc[d] < max_task_day] or window
            d = min(cands, key=lambda day: (load.get(day, 0.0) / max(_cap(day, wd_cap, we_cap), 0.1), day))
            alloc[d] += step
            load[d] = load.get(d, 0.0) + step
            remaining -= step
        for d, h in alloc.items():
            if h > 0:
                rows.append({"date": d, "task_id": t["id"], "subject": t["subject"], "title": t["title"],
                             "deadline": t["deadline"], "hours": h})
    plan = pd.DataFrame(rows, columns=PLAN_COLUMNS)
    return plan.sort_values(["date", "deadline"]).reset_index(drop=True)
