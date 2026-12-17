"""SQLite storage for tasks (the optional Database layer)."""
from __future__ import annotations

import sqlite3
from contextlib import closing
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

DB_PATH = Path(__file__).resolve().parent / "deadline_clash.db"
COLUMNS = ["id", "subject", "title", "task_type", "deadline", "effort_hours", "priority", "done"]


def _connect() -> sqlite3.Connection:
    return sqlite3.connect(DB_PATH)


def init_db() -> None:
    with closing(_connect()) as conn, conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS tasks (
                id           INTEGER PRIMARY KEY AUTOINCREMENT,
                subject      TEXT NOT NULL,
                title        TEXT NOT NULL,
                task_type    TEXT NOT NULL,
                deadline     TEXT NOT NULL,
                effort_hours REAL NOT NULL,
                priority     TEXT NOT NULL,
                done         INTEGER NOT NULL DEFAULT 0,
                completed_on TEXT
            )
            """
        )
        cols = [r[1] for r in conn.execute("PRAGMA table_info(tasks)")]
        if "completed_on" not in cols:  # migrate databases created by older versions
            conn.execute("ALTER TABLE tasks ADD COLUMN completed_on TEXT")


def add_task(subject: str, title: str, task_type: str, deadline, effort_hours: float, priority: str) -> None:
    with closing(_connect()) as conn, conn:
        conn.execute(
            "INSERT INTO tasks (subject, title, task_type, deadline, effort_hours, priority) VALUES (?,?,?,?,?,?)",
            (subject, title, task_type, pd.Timestamp(deadline).date().isoformat(), float(effort_hours), priority),
        )


def get_tasks(include_done: bool = False) -> pd.DataFrame:
    query = "SELECT id, subject, title, task_type, deadline, effort_hours, priority, done FROM tasks"
    if not include_done:
        query += " WHERE done = 0"
    query += " ORDER BY deadline, id"
    with closing(_connect()) as conn:
        df = pd.read_sql_query(query, conn)
    return df


def set_done(task_id: int, done: bool = True) -> None:
    with closing(_connect()) as conn, conn:
        conn.execute(
            "UPDATE tasks SET done = ?, completed_on = ? WHERE id = ?",
            (int(done), date.today().isoformat() if done else None, int(task_id)),
        )


def get_completed() -> pd.DataFrame:
    """Finished tasks with their completion date (used for trend analytics)."""
    with closing(_connect()) as conn:
        df = pd.read_sql_query(
            "SELECT id, subject, title, task_type, deadline, effort_hours, priority, completed_on "
            "FROM tasks WHERE done = 1",
            conn,
        )
    df["deadline"] = pd.to_datetime(df["deadline"], errors="coerce")
    df["completed_on"] = pd.to_datetime(df["completed_on"], errors="coerce")
    return df


def delete_task(task_id: int) -> None:
    with closing(_connect()) as conn, conn:
        conn.execute("DELETE FROM tasks WHERE id = ?", (int(task_id),))


def clear_tasks() -> None:
    with closing(_connect()) as conn, conn:
        conn.execute("DELETE FROM tasks")


def count_done() -> int:
    with closing(_connect()) as conn:
        return conn.execute("SELECT COUNT(*) FROM tasks WHERE done = 1").fetchone()[0]


def load_sample(start: date) -> None:
    """Insert demo tasks relative to the planning start date (mirrors the sample dashboard)."""
    samples = [
        ("Computer Networks", "CN Assignment", "Assignment", 3, 5.0, "High"),
        ("Machine Learning", "ML Lab Record", "Lab Record", 4, 6.0, "Medium"),
        ("DBMS", "DBMS Review", "Review", 4, 7.0, "High"),
        ("Cloud Computing", "Cloud Assignment", "Assignment", 5, 6.0, "Medium"),
        ("Mini Project", "Mini Project Report", "Project", 8, 10.0, "High"),
        ("DBMS", "DBMS Quiz Prep", "Quiz", 12, 3.0, "Low"),
    ]
    for subject, title, ttype, offset, effort, prio in samples:
        add_task(subject, title, ttype, start + timedelta(days=offset), effort, prio)
