"""The journal, an append-only event log per task in SQLite, plus the ledger of side effects.

Sessions rebuild their state by replaying their events, so a restarted session, or a new process,
continues where the last one stopped without calling the model again for steps it already took.
The calls are synchronous because local SQLite writes are fast, which keeps the code easy to read.
"""
from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path


class Journal:
    def __init__(self, path: str | Path):
        self.db = sqlite3.connect(str(path), isolation_level=None, check_same_thread=False)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("CREATE TABLE IF NOT EXISTS events (seq INTEGER PRIMARY KEY AUTOINCREMENT, task TEXT NOT NULL,"
                        " kind TEXT NOT NULL, payload TEXT NOT NULL, at REAL NOT NULL)")
        self.db.execute("CREATE INDEX IF NOT EXISTS events_task ON events (task, seq)")
        self.db.execute("CREATE TABLE IF NOT EXISTS effects (key TEXT PRIMARY KEY, status TEXT NOT NULL,"
                        " result TEXT, updated REAL NOT NULL)")

    def append(self, task: str, kind: str, payload: dict) -> int:
        cursor = self.db.execute("INSERT INTO events (task, kind, payload, at) VALUES (?, ?, ?, ?)",
                                 (task, kind, json.dumps(payload), time.time()))
        return cursor.lastrowid

    def events(self, task: str) -> list[tuple[str, dict]]:
        rows = self.db.execute("SELECT kind, payload FROM events WHERE task = ? ORDER BY seq", (task,))
        return [(kind, json.loads(payload)) for kind, payload in rows]

    def tasks(self) -> list[str]:
        rows = self.db.execute("SELECT task FROM events WHERE kind = 'task' ORDER BY seq")
        return [task for (task,) in rows]

    def unfinished(self) -> list[str]:
        finished = {task for (task,) in self.db.execute("SELECT DISTINCT task FROM events WHERE kind = 'final'")}
        return [task for task in self.tasks() if task not in finished]

    def effect(self, key: str) -> dict | None:
        row = self.db.execute("SELECT status, result FROM effects WHERE key = ?", (key,)).fetchone()
        return {"status": row[0], "result": row[1]} if row else None

    def record_effect(self, key: str, status: str, result: str | None = None) -> None:
        self.db.execute("INSERT INTO effects (key, status, result, updated) VALUES (?, ?, ?, ?) ON CONFLICT(key)"
                        " DO UPDATE SET status = excluded.status, result = excluded.result, updated = excluded.updated",
                        (key, status, result, time.time()))

    def close(self) -> None:
        self.db.close()
