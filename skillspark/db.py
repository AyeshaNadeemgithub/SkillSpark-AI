"""SQLite persistence (stdlib sqlite3 only). Schema follows TRD section 7 / Design section 5:

    users               user_id PK, name, description, experience_years, hours_per_week, has_sewing_machine,
                        has_smartphone, created_at
    user_skills         user_skill_id PK, user_id FK -> users, skill_id
    opportunities       opportunity_id PK, title, category, required_skills, required_equipment, min_experience_years
    learning_activities activity_id PK, skill_id, prerequisite, learning_hours        (one row per prerequisite edge)
    predictions         prediction_id PK, user_id FK -> users, opportunity_id FK -> opportunities,
                        predicted_income, low, high, currency, period, prediction_date

`opportunities` and `learning_activities` are reference tables, refreshed from data/ on every connection so they
always match the CSV/JSON files the models use. Training data stays in CSV files (TRD section 7).
Only what the prototype needs is stored: no phone numbers, addresses or IDs.
"""
from __future__ import annotations

import sqlite3
from contextlib import closing
from datetime import datetime

from .config import DB_PATH
from .data_loader import load_graph_spec, load_opportunities
from .schema import IncomeEstimate, UserProfile

SCHEMA = """
PRAGMA foreign_keys = ON;
CREATE TABLE IF NOT EXISTS users (
    user_id            INTEGER PRIMARY KEY AUTOINCREMENT,
    name               TEXT NOT NULL,
    description        TEXT NOT NULL DEFAULT '',
    experience_years   REAL NOT NULL CHECK (experience_years >= 0),
    hours_per_week     REAL NOT NULL CHECK (hours_per_week >= 0),
    has_sewing_machine INTEGER NOT NULL CHECK (has_sewing_machine IN (0, 1)),
    has_smartphone     INTEGER NOT NULL CHECK (has_smartphone IN (0, 1)),
    created_at         TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS user_skills (
    user_skill_id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id       INTEGER NOT NULL REFERENCES users(user_id) ON DELETE CASCADE,
    skill_id      TEXT NOT NULL,
    UNIQUE (user_id, skill_id));
CREATE TABLE IF NOT EXISTS opportunities (
    opportunity_id       TEXT PRIMARY KEY,
    title                TEXT NOT NULL,
    category             TEXT NOT NULL,
    required_skills      TEXT NOT NULL,
    required_equipment   TEXT NOT NULL,
    min_experience_years REAL NOT NULL);
CREATE TABLE IF NOT EXISTS learning_activities (
    activity_id    INTEGER PRIMARY KEY AUTOINCREMENT,
    skill_id       TEXT NOT NULL,
    prerequisite   TEXT,
    learning_hours REAL NOT NULL,
    UNIQUE (skill_id, prerequisite));
CREATE TABLE IF NOT EXISTS predictions (
    prediction_id    INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id          INTEGER NOT NULL REFERENCES users(user_id) ON DELETE CASCADE,
    opportunity_id   TEXT NOT NULL REFERENCES opportunities(opportunity_id),
    predicted_income REAL NOT NULL,
    low              REAL NOT NULL,
    high             REAL NOT NULL,
    currency         TEXT NOT NULL DEFAULT 'PKR',
    period           TEXT NOT NULL DEFAULT 'month',
    prediction_date  TEXT NOT NULL);
"""


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def _seed_reference_tables(conn: sqlite3.Connection) -> None:
    rows = []
    for o in load_opportunities().itertuples():
        equipment = [e for e, needed in (("sewing machine", o.needs_machine), ("smartphone", o.needs_smartphone)) if needed]
        rows.append((o.opportunity_id, o.title, o.category, ";".join(o.required_skills), ";".join(equipment),
                     float(o.min_experience_years)))
    conn.executemany("INSERT OR REPLACE INTO opportunities VALUES (?, ?, ?, ?, ?, ?)", rows)
    conn.execute("DELETE FROM learning_activities")
    acts = []
    for skill, spec in load_graph_spec()["skills"].items():
        for pre in spec["prereqs"] or [None]:
            acts.append((skill, pre, float(spec["hours"])))
    conn.executemany("INSERT INTO learning_activities (skill_id, prerequisite, learning_hours) VALUES (?, ?, ?)", acts)


def _migrate_old_profiles(conn: sqlite3.Connection) -> None:
    """Version 1 kept whole profiles as JSON in a `profiles` table. Copy them into `users` once, then drop it."""
    if not conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='profiles'").fetchone():
        return
    import json
    for name, profile_json, created in conn.execute("SELECT name, profile_json, created_at FROM profiles ORDER BY id").fetchall():
        _insert_user(conn, UserProfile.from_dict(json.loads(profile_json)), created)
    conn.execute("DROP TABLE profiles")


def _connect(path=None) -> sqlite3.Connection:
    conn = sqlite3.connect(path or DB_PATH)
    conn.executescript(SCHEMA)
    with conn:
        _seed_reference_tables(conn)
        _migrate_old_profiles(conn)
    return conn


def _insert_user(conn: sqlite3.Connection, profile: UserProfile, created_at: str | None = None) -> int:
    cur = conn.execute(
        "INSERT INTO users (name, description, experience_years, hours_per_week, has_sewing_machine, has_smartphone, created_at)"
        " VALUES (?, ?, ?, ?, ?, ?, ?)",
        (profile.name or "unnamed", profile.description or "", max(0.0, float(profile.experience_years)),
         max(0.0, float(profile.hours_per_week)), int(bool(profile.has_sewing_machine)),
         int(bool(profile.has_smartphone)), created_at or _now()))
    uid = cur.lastrowid
    conn.executemany("INSERT OR IGNORE INTO user_skills (user_id, skill_id) VALUES (?, ?)",
                     [(uid, s) for s in sorted(set(profile.skills))])
    return uid


# ------------------------------------------------------------------ public API (unchanged for the app)
def save_profile(profile: UserProfile, path=None) -> int:
    with closing(_connect(path)) as conn, conn:
        return _insert_user(conn, profile)


def list_profiles(path=None) -> list[tuple[int, str, str]]:
    with closing(_connect(path)) as conn:
        return conn.execute("SELECT user_id, name, created_at FROM users ORDER BY user_id DESC").fetchall()


def load_profile(profile_id: int, path=None) -> UserProfile | None:
    with closing(_connect(path)) as conn:
        row = conn.execute("SELECT name, description, experience_years, hours_per_week, has_sewing_machine, has_smartphone"
                           " FROM users WHERE user_id = ?", (profile_id,)).fetchone()
        if row is None:
            return None
        skills = [s for (s,) in conn.execute("SELECT skill_id FROM user_skills WHERE user_id = ? ORDER BY skill_id",
                                            (profile_id,))]
    return UserProfile(name=row[0], description=row[1], skills=skills, experience_years=row[2], hours_per_week=row[3],
                       has_sewing_machine=bool(row[4]), has_smartphone=bool(row[5]))


def save_prediction(user_id: int, opportunity_id: str, estimate: IncomeEstimate, path=None) -> int:
    with closing(_connect(path)) as conn, conn:
        cur = conn.execute(
            "INSERT INTO predictions (user_id, opportunity_id, predicted_income, low, high, prediction_date)"
            " VALUES (?, ?, ?, ?, ?, ?)",
            (user_id, opportunity_id, estimate.monthly_income, estimate.low, estimate.high, _now()))
        return cur.lastrowid


def list_predictions(user_id: int, path=None) -> list[tuple]:
    with closing(_connect(path)) as conn:
        return conn.execute(
            "SELECT p.prediction_id, o.title, p.predicted_income, p.low, p.high, p.currency, p.period, p.prediction_date"
            " FROM predictions p JOIN opportunities o USING (opportunity_id) WHERE p.user_id = ? ORDER BY p.prediction_id",
            (user_id,)).fetchall()
