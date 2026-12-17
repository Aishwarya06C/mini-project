# Deadline Clash Detector

An intelligent academic workload planner. Enter your tasks and deadlines; it detects
clashes, shows workload heatmaps, predicts risky tasks and builds an optimised study plan.

## Run it
```bash
python -m venv venv && source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```
Then click **Load sample data** in the sidebar to see a demo.

## Architecture (matches the diagram)
| File | Layer | Tech |
|---|---|---|
| `app.py` | Frontend: input form, dashboard, plan display | Streamlit, Plotly |
| `processing.py` | Data processing: clean, extract deadlines, workload scores | Pandas |
| `analysis.py` | Workload analysis and clash detection | Pandas/NumPy |
| `risk.py` | ML risk prediction (Low/Medium/High), optional | scikit-learn |
| `optimizer.py` | Optimisation engine: distributes and balances workload | Google OR-Tools (CP-SAT) |
| `db.py` | Storage for tasks (optional) | SQLite |

## New: Insights & ML tab
- **Auto-generated insights**: busiest week, heaviest day, subject share of effort, % high-risk tasks.
- **ML evaluation**: hold-out and 5-fold accuracy, precision/recall/F1, confusion matrix, feature importance.
- **Completion trends**: tasks finished per week, on-time rate and average days early (mark tasks done in *Manage*).

## How it works
1. **Clash detection**: each task's effort is assumed to land in the last N days before its deadline
   (the "crunch window"). Days exceeding your comfortable hours, and days with multiple deadlines, raise alerts.
2. **Risk prediction**: a RandomForest scores each task from effort, days left, priority, task type and
   nearby deadlines. It is bootstrapped on synthetic patterns; replace `_train_data()` in `risk.py`
   with your real completion history to personalise it.
3. **Optimisation**: CP-SAT splits tasks into 30-minute slots across available days, minimising
   over-capacity hours, then the busiest day, then lateness for high-priority work.
   If OR-Tools is missing, a greedy balancer is used instead.

## Ideas to extend
Google Calendar sync, email/push reminders, exam-timetable import, learning from actual time spent.
