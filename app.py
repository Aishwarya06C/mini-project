"""Deadline Clash Detector - Streamlit front end.

Run with:  streamlit run app.py
"""
from __future__ import annotations

import html
import math
from datetime import date

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import db
from analysis import (capacity_series, completion_trends, daily_load, detect_clashes, generate_insights,
                      heatmap_matrix, weekly_summary)
from optimizer import optimize_plan, plan_daily_load
from processing import PRIORITIES, TASK_TYPES, clean_tasks
from risk import evaluate_model, predict_risk

st.set_page_config(page_title="Deadline Clash Detector", page_icon="📅", layout="wide")
db.init_db()

PALETTE = ["#7A1F33", "#6E8F69", "#B38B00", "#A95D70", "#9BB794", "#C69A5B", "#D9A0A8", "#668B74"]
RISK_ICON = {"Low": "🟢", "Medium": "🟡", "High": "🔴"}
HEAT_SCALE = [[0, "#EAF0E5"], [0.5, "#E3C7A0"], [1, "#7A1F33"]]

st.markdown(
    """
    <style>
    :root {
        --cream: #FFF8E7;
        --bordeaux: #7A1F33;
        --pastel-green: #DCE8D4;
    }
    .stApp {background-color: var(--cream);}
    [data-testid="stSidebar"] {
        background-color: #F3E7C6;
        border-right: 1px solid rgba(122,31,51,.12);
    }
    h1, h2, h3, [data-testid="stMetricLabel"] {color: var(--bordeaux) !important;}
    [data-testid="stMetricValue"] {color: #4C2631 !important;}
    [data-testid="stMetric"] {
        background: rgba(220,232,212,.68);
        border: 1px solid rgba(122,31,51,.10);
        border-radius: 14px;
        padding: 14px;
    }
    .stTabs [data-baseweb="tab"] {color: #5E4A43;}
    .stTabs [aria-selected="true"] {
        color: var(--bordeaux);
        border-bottom-color: var(--bordeaux);
    }
    .dl-row {
        padding: 8px 10px;
        margin-bottom: 5px;
        border-left: 4px solid #9BB794;
        background: rgba(220,232,212,.45);
        border-radius: 8px;
        border-bottom: 0;
    }
    .stAlert {border-radius: 10px;}
    .stButton > button {
        border-color: var(--bordeaux);
        color: var(--bordeaux);
        border-radius: 8px;
    }
    .stButton > button:hover {
        background-color: var(--bordeaux);
        color: #FFF8E7;
        border-color: var(--bordeaux);
    }
    hr {border-color: rgba(122,31,51,.12);}
    </style>
    """,
    unsafe_allow_html=True,
)
st.title("📅 Deadline Clash Detector")
st.caption("An intelligent academic workload planning system: detect overlapping deadlines, "
           "analyse workload and get an optimised study plan.")

# ----------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("⚙️ Planner settings")
    start = pd.Timestamp(st.date_input("Planning starts", value=date.today()))
    wd_cap = st.slider("Comfortable hours / weekday", 1.0, 10.0, 4.0, 0.5)
    we_cap = st.slider("Comfortable hours / weekend day", 0.0, 12.0, 5.0, 0.5)
    window = st.slider("Crunch window (days you usually work before a deadline)", 2, 10, 5)
    max_task_day = st.slider("Max hours on one task per day", 1.0, 8.0, 3.0, 0.5)
    use_ml = st.toggle("ML risk prediction (scikit-learn)", value=True)
    st.divider()
    if st.button("Load sample data"):
        db.load_sample(start.date())
        st.rerun()
    if st.button("Delete ALL tasks"):
        db.clear_tasks()
        st.rerun()

# ----------------------------------------------------------------- data pipeline
raw = db.get_tasks()
tasks = clean_tasks(raw, start)
overdue = tasks[tasks["overdue"]] if not tasks.empty else tasks
active = tasks[~tasks["overdue"]].copy() if not tasks.empty else tasks.copy()
active = predict_risk(active, use_ml=use_ml)

grid_start = start - pd.Timedelta(days=start.dayofweek)
last_deadline = active["deadline"].max() if not active.empty else start
n_weeks = int(min(12, max(4, math.ceil(((last_deadline - grid_start).days + 1) / 7))))
n_days = n_weeks * 7

load = daily_load(active, grid_start, n_days, start, window)
caps = capacity_series(load.index, wd_cap, we_cap)
alerts = detect_clashes(active, load, caps, window)
weekly = weekly_summary(active, load, caps)


@st.cache_data(show_spinner="Optimising your plan with OR-Tools...")
def build_plan(df: pd.DataFrame, start_: pd.Timestamp, wd: float, we: float, per_task: float):
    return optimize_plan(df, start_, wd, we, per_task)


subjects = sorted(tasks["subject"].unique()) if not tasks.empty else []
color_of = {s: PALETTE[i % len(PALETTE)] for i, s in enumerate(subjects)}

tab_dash, tab_add, tab_plan, tab_ml, tab_manage = st.tabs(
    ["📊 Dashboard", "➕ Add tasks", "🗓️ Study plan", "🧠 Insights & ML", "🗂️ Manage"])

# ----------------------------------------------------------------- DASHBOARD
with tab_dash:
    if active.empty:
        st.info("No upcoming tasks yet. Add some in the **Add tasks** tab, or click **Load sample data** in the sidebar.")
    else:
        high_risk = int((active["risk"] == "High").sum())
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Upcoming tasks", len(active))
        c2.metric("Total effort", f"{active['effort_hours'].sum():.1f} h")
        c3.metric("Clash alerts", len(alerts))
        c4.metric("High-risk tasks", high_risk)

        if not overdue.empty:
            st.error("Overdue: " + ", ".join(overdue["title"]))

        st.subheader("🚨 Clash alerts")
        if not alerts:
            st.success("No clashes detected. Your workload looks well spread out.")
        else:
            for a in alerts[:6]:
                (st.error if a["severity"] == "High" else st.warning)(f"**{a['title']}**  \n{a['detail']}")
            if len(alerts) > 6:
                with st.expander(f"Show {len(alerts) - 6} more alerts"):
                    for a in alerts[6:]:
                        st.write(f"- **{a['title']}**: {a['detail']}")

        left, right = st.columns([1, 1])
        with left:
            st.subheader("Upcoming deadlines")
            for r in active.itertuples():
                dot = f"<span style='color:{color_of.get(r.subject, '#888')}'>●</span>"
                st.markdown(
                    f"<div class='dl-row'>{dot} <b>{html.escape(r.title)}</b> "
                    f"<span style='opacity:.7'>({html.escape(r.subject)})</span><br>"
                    f"{r.deadline:%a %d %b} · {r.days_left}d left · {r.effort_hours:g}h · "
                    f"{RISK_ICON[r.risk]} {r.risk} risk ({r.risk_pct:.0f}%)</div>",
                    unsafe_allow_html=True,
                )
        with right:
            st.subheader("Workload heatmap")
            z = heatmap_matrix(load)
            fig = go.Figure(go.Heatmap(
                z=z, x=[f"Week {i + 1}" for i in range(z.shape[1])],
                y=["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"],
                colorscale=HEAT_SCALE, zmin=0, texttemplate="%{z:.1f}",
                colorbar=dict(title="Hours"),
                hovertemplate="%{y}, %{x}: %{z:.1f} h<extra></extra>",
            ))
            fig.update_yaxes(autorange="reversed")
            fig.update_layout(height=340, margin=dict(l=10, r=10, t=10, b=10))
            st.plotly_chart(fig)

        st.subheader("Daily workload vs. your capacity")
        shown = load[load.index >= start]
        colors = ["#7A1F33" if h > caps.loc[d] + 1e-9 else "#B9CFAF" for d, h in shown.items()]
        fig2 = go.Figure()
        fig2.add_bar(x=shown.index, y=shown.values, marker_color=colors, name="Expected hours")
        fig2.add_scatter(x=shown.index, y=caps.loc[shown.index], mode="lines", name="Capacity",
                         line=dict(color="#7A1F33", dash="dash", shape="hv"))
        fig2.update_layout(height=320, margin=dict(l=10, r=10, t=10, b=10), yaxis_title="Hours",
                           legend=dict(orientation="h"))
        st.plotly_chart(fig2)

        st.subheader("Weekly summary")
        st.dataframe(weekly, hide_index=True)

        st.subheader("Task timeline")
        tl = active.copy()
        tl["Start"] = [max(start, d - pd.Timedelta(days=window - 1)) for d in tl["deadline"]]
        tl["End"] = tl["deadline"] + pd.Timedelta(days=1)
        fig3 = px.timeline(tl, x_start="Start", x_end="End", y="title", color="subject",
                           color_discrete_map=color_of)
        fig3.update_yaxes(autorange="reversed", title="")
        fig3.update_layout(height=60 + 40 * len(tl), margin=dict(l=10, r=10, t=10, b=10))
        st.plotly_chart(fig3)

# ----------------------------------------------------------------- ADD TASKS
with tab_add:
    st.subheader("Enter academic details")
    with st.form("add_task", clear_on_submit=True):
        c1, c2 = st.columns(2)
        subject = c1.text_input("Subject", placeholder="e.g. DBMS")
        title = c2.text_input("Task title", placeholder="e.g. Unit 3 assignment")
        c3, c4 = st.columns(2)
        task_type = c3.selectbox("Task type", TASK_TYPES)
        priority = c4.selectbox("Priority", PRIORITIES, index=1)
        c5, c6 = st.columns(2)
        deadline = c5.date_input("Deadline", value=date.today() + pd.Timedelta(days=7))
        effort = c6.number_input("Estimated effort (hours)", min_value=0.5, max_value=60.0, value=2.0, step=0.5)
        if st.form_submit_button("Add task"):
            if not title.strip():
                st.error("Please enter a task title.")
            else:
                db.add_task(subject.strip() or "General", title.strip(), task_type, deadline, effort, priority)
                st.success(f"Added '{title.strip()}'.")
                st.rerun()

    st.divider()
    st.subheader("Bulk import (CSV)")
    template = pd.DataFrame([{"subject": "DBMS", "title": "Lab record", "task_type": "Lab Record",
                              "deadline": str(date.today() + pd.Timedelta(days=6)),
                              "effort_hours": 2.5, "priority": "High"}])
    st.download_button("Download CSV template", template.to_csv(index=False), "tasks_template.csv", "text/csv")
    up = st.file_uploader("Upload a CSV", type="csv")
    if up is not None and st.button("Import tasks"):
        try:
            data = pd.read_csv(up)
            need = {"subject", "title", "task_type", "deadline", "effort_hours", "priority"}
            if not need.issubset(data.columns):
                st.error(f"CSV must contain columns: {', '.join(sorted(need))}")
            else:
                n = 0
                for row in data.itertuples():
                    db.add_task(str(row.subject), str(row.title), str(row.task_type), row.deadline,
                                float(row.effort_hours), str(row.priority))
                    n += 1
                st.success(f"Imported {n} tasks.")
                st.rerun()
        except Exception as exc:  # noqa: BLE001
            st.error(f"Could not import: {exc}")

# ----------------------------------------------------------------- STUDY PLAN
with tab_plan:
    if active.empty:
        st.info("Add tasks first to generate a study plan.")
    else:
        cols = ["id", "subject", "title", "deadline", "effort_hours", "priority_score"]
        plan, solver_name, overflow = build_plan(active[cols], start, wd_cap, we_cap, max_task_day)
        plan_load = plan_daily_load(plan)

        c1, c2, c3 = st.columns(3)
        c1.metric("Peak day: before", f"{load[load.index >= start].max():.1f} h")
        c2.metric("Peak day: optimised", f"{plan_load.max():.1f} h" if not plan_load.empty else "-")
        c3.metric("Hours over capacity", f"{overflow:.1f} h")
        st.caption(f"Solver: {solver_name}")
        if overflow > 0:
            st.warning("Your deadlines need more hours than your capacity allows. Consider raising your daily "
                       "limit, negotiating an extension or reducing scope for lower-priority tasks.")
        else:
            st.success("A feasible plan exists within your daily limits.")

        fig = px.bar(plan, x="date", y="hours", color="title", labels={"hours": "Hours", "date": ""})
        fig.update_layout(height=340, margin=dict(l=10, r=10, t=10, b=10), legend_title="")
        st.plotly_chart(fig)

        st.subheader("Day-wise study plan")
        plan_days = pd.date_range(start, plan["deadline"].max())
        week_start = plan_days - pd.to_timedelta(plan_days.dayofweek, unit="D")
        for wi, (ws, days) in enumerate(pd.Series(plan_days, index=plan_days).groupby(week_start), start=1):
            week_hours = plan[plan["date"].isin(days)]["hours"].sum()
            with st.expander(f"Week of {ws:%d %b}  ·  {week_hours:.1f} h", expanded=(wi == 1)):
                for d in days:
                    items = plan[plan["date"] == d]
                    if items.empty:
                        st.markdown(f"**{d:%a %d %b}**: _Buffer / pending tasks_")
                    else:
                        parts = "; ".join(f"{r.title} ({r.hours:g}h)" for r in items.itertuples())
                        st.markdown(f"**{d:%a %d %b}** · {items['hours'].sum():g}h: {parts}")

        out = plan.assign(date=plan["date"].dt.strftime("%Y-%m-%d"), deadline=plan["deadline"].dt.strftime("%Y-%m-%d"))
        st.download_button("⬇️ Download plan (CSV)", out.drop(columns=["task_id"]).to_csv(index=False),
                           "study_plan.csv", "text/csv")

        st.subheader("Task-wise recommendations")
        for r in active.sort_values(["risk_pct", "deadline"], ascending=[False, True]).itertuples():
            tip = ("Start immediately and block focused time" if r.risk == "High"
                   else "Begin within the next few days" if r.risk == "Medium"
                   else "Low pressure: schedule it in spare slots")
            st.markdown(f"{RISK_ICON[r.risk]} **{r.title}** · due {r.deadline:%d %b} · {tip}.")

# ----------------------------------------------------------------- INSIGHTS & ML
with tab_ml:
    st.subheader("💡 Auto-generated insights")
    for line in generate_insights(active, load, caps, weekly, alerts):
        st.markdown(f"- {line}")

    if not active.empty:
        st.subheader("Predicted risk distribution")
        dist = active["risk"].value_counts().reindex(["Low", "Medium", "High"], fill_value=0).reset_index()
        dist.columns = ["Risk", "Tasks"]
        figr = px.bar(dist, x="Risk", y="Tasks", color="Risk",
                      color_discrete_map={"Low": "#10b981", "Medium": "#f59e0b", "High": "#ef4444"})
        figr.update_layout(height=280, showlegend=False, margin=dict(l=10, r=10, t=10, b=10))
        st.plotly_chart(figr)

    st.subheader("ML model evaluation")
    ev = evaluate_model()
    if ev is None:
        st.info("Install scikit-learn to see model evaluation.")
    else:
        m1, m2, m3 = st.columns(3)
        m1.metric("Hold-out accuracy", f"{ev['accuracy'] * 100:.1f}%")
        m2.metric("5-fold CV accuracy", f"{ev['cv_accuracy'] * 100:.1f}%")
        m3.metric("Train / test rows", f"{ev['n_train']} / {ev['n_test']}")
        st.caption("Random Forest (120 trees, depth 6). Evaluated on synthetic 'past pattern' data, "
                   "so this shows the model learned the risk pattern. Replace the training data with "
                   "real completion history to measure real-world accuracy.")

        rep = pd.DataFrame(ev["report"]).T.loc[["Low", "Medium", "High"], ["precision", "recall", "f1-score", "support"]]
        st.dataframe(rep.round(3))

        cc1, cc2 = st.columns(2)
        with cc1:
            st.markdown("**Confusion matrix**")
            figc = go.Figure(go.Heatmap(z=ev["confusion"], x=["Low", "Medium", "High"], y=["Low", "Medium", "High"],
                                        colorscale=HEAT_SCALE, texttemplate="%{z}", showscale=False))
            figc.update_xaxes(title="Predicted")
            figc.update_yaxes(title="Actual", autorange="reversed")
            figc.update_layout(height=300, margin=dict(l=10, r=10, t=10, b=10))
            st.plotly_chart(figc)
        with cc2:
            st.markdown("**Feature importance**")
            imp = pd.Series(ev["importance"]).sort_values()
            figi = go.Figure(go.Bar(x=imp.values, y=imp.index, orientation="h", marker_color="#7A1F33"))
            figi.update_layout(height=300, margin=dict(l=10, r=10, t=10, b=10))
            st.plotly_chart(figi)

    st.subheader("📈 Completion trends")
    trends = completion_trends(db.get_completed())
    if not trends:
        st.info("Mark tasks as done in the **Manage** tab to build your completion history.")
    else:
        t1, t2, t3 = st.columns(3)
        t1.metric("Tasks completed", trends["total"])
        t2.metric("On-time rate", f"{trends['on_time_rate']:.0f}%")
        t3.metric("Avg. days early", f"{trends['avg_days_early']:.1f}")
        figt = px.bar(trends["weekly"], x="week", y="completed", hover_data=["hours"],
                      labels={"week": "Week starting", "completed": "Tasks completed"})
        figt.update_layout(height=280, margin=dict(l=10, r=10, t=10, b=10))
        st.plotly_chart(figt)

# ----------------------------------------------------------------- MANAGE
with tab_manage:
    st.subheader("Your tasks")
    if tasks.empty:
        st.info("Nothing here yet.")
    else:
        for r in tasks.itertuples():
            c1, c2, c3 = st.columns([6, 1, 1])
            flag = "⛔ overdue · " if r.overdue else ""
            c1.markdown(f"**{html.escape(r.title)}** ({html.escape(r.subject)}) · {flag}{r.deadline:%d %b} · "
                        f"{r.effort_hours:g}h · {r.priority}")
            if c2.button("✅", key=f"done_{r.id}", help="Mark done"):
                db.set_done(r.id)
                st.rerun()
            if c3.button("🗑️", key=f"del_{r.id}", help="Delete"):
                db.delete_task(r.id)
                st.rerun()
    st.caption(f"Completed so far: {db.count_done()}")
