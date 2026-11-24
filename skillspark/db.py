"""SQLite persistence for saved user profiles (stdlib sqlite3 only)."""
from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from datetime import datetime

from .config import DB_PATH
from .schema import UserProfile


def _connect(path=None) -> sqlite3.Connection:
    conn = sqlite3.connect(path or DB_PATH)
    conn.execute("""CREATE TABLE IF NOT EXISTS profiles (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        name TEXT NOT NULL,
        profile_json TEXT NOT NULL,
        created_at TEXT NOT NULL)""")
    return conn


def save_profile(profile: UserProfile, path=None) -> int:
    with closing(_connect(path)) as conn, conn:
        cur = conn.execute("INSERT INTO profiles (name, profile_json, created_at) VALUES (?, ?, ?)",
                           (profile.name or "unnamed", json.dumps(profile.to_dict(), ensure_ascii=False),
                            datetime.now().isoformat(timespec="seconds")))
        return cur.lastrowid


def list_profiles(path=None) -> list[tuple[int, str, str]]:
    with closing(_connect(path)) as conn:
        return conn.execute("SELECT id, name, created_at FROM profiles ORDER BY id DESC").fetchall()


def load_profile(profile_id: int, path=None) -> UserProfile | None:
    with closing(_connect(path)) as conn:
        row = conn.execute("SELECT profile_json FROM profiles WHERE id = ?", (profile_id,)).fetchone()
    return UserProfile.from_dict(json.loads(row[0])) if row else None
