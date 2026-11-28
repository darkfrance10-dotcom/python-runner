"""Versioned learned-state store (Stage 2 foundation — audit F-03).

One SQLite file, ``state/predator/state.db`` by default (committed back by
the relay chain, like ``paper.db``). Every later stage persists here:
model weights, Platt parameters, skill-pair buffers, HMM params, risk
state (peak / max drawdown / day-start equity — audit F-02).

Contract:
- ``save_state(name, version, payload_json, run_id)`` — payload must be
  valid JSON; the write is a single SQLite transaction (atomic: a crash
  mid-save leaves either the old row or the new row, never a torn one).
- ``load_state(name, expected_version=None)`` — returns a ``StateRecord``
  or None. An older version loads WITH a warning (``version_mismatch`` is
  set on the record) and never crashes; a corrupt payload logs a warning
  and returns None, never crashes.
- ``list_states()`` — inventory for startup logs / debugging.
- Schema is versioned (``meta.schema_version``); a future migration bumps
  it explicitly instead of silently changing the table.
"""
from __future__ import annotations

import json
import logging
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from data.store import repo_root

log = logging.getLogger("predator.data.state_store")

SCHEMA_VERSION = 1
DEFAULT_DB = repo_root() / "state" / "predator" / "state.db"


@dataclass
class StateRecord:
    name: str
    version: int
    payload: str       # raw JSON text (caller parses it)
    run_id: str
    updated_at: float
    version_mismatch: bool = False

    def payload_json(self):
        return json.loads(self.payload)


class StateStore:
    def __init__(self, db_path=None):
        self.db_path = Path(db_path) if db_path is not None else Path(DEFAULT_DB)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.db_path))
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._init_schema()

    def _init_schema(self) -> None:
        with self._conn:
            self._conn.execute(
                "CREATE TABLE IF NOT EXISTS meta (k TEXT PRIMARY KEY, v TEXT)")
            self._conn.execute(
                "CREATE TABLE IF NOT EXISTS states ("
                "  name TEXT PRIMARY KEY, version INTEGER NOT NULL,"
                "  payload TEXT NOT NULL, run_id TEXT NOT NULL,"
                "  updated_at REAL NOT NULL)")
            row = self._conn.execute(
                "SELECT v FROM meta WHERE k='schema_version'").fetchone()
            if row is None:
                self._conn.execute(
                    "INSERT INTO meta (k, v) VALUES ('schema_version', ?)",
                    (str(SCHEMA_VERSION),))
            elif int(row[0]) != SCHEMA_VERSION:
                # No migration exists yet; a future version adds one here.
                # Never crash on an unknown schema — warn and keep working.
                log.warning("state.db schema_version=%s, code expects %s; "
                            "continuing without migration", row[0], SCHEMA_VERSION)

    # ------------------------------------------------------------------ API
    def save_state(self, name: str, version: int, payload_json: str,
                   run_id: str) -> None:
        """Atomic upsert. Raises ValueError if the payload is not valid JSON."""
        json.loads(payload_json)  # validate before touching the DB
        with self._conn:  # one transaction: atomic
            self._conn.execute(
                "INSERT INTO states (name, version, payload, run_id, updated_at)"
                " VALUES (?, ?, ?, ?, ?)"
                " ON CONFLICT(name) DO UPDATE SET version=excluded.version,"
                "  payload=excluded.payload, run_id=excluded.run_id,"
                "  updated_at=excluded.updated_at",
                (name, int(version), payload_json, run_id, time.time()))

    def load_state(self, name: str, expected_version: Optional[int] = None):
        """Load one state. Old version -> warning + record (never a crash)."""
        row = self._conn.execute(
            "SELECT name, version, payload, run_id, updated_at FROM states"
            " WHERE name=?", (name,)).fetchone()
        if row is None:
            return None
        try:
            json.loads(row[2])  # corrupt payload: warn, return None
        except (ValueError, TypeError):
            log.warning("state %r: stored payload is not valid JSON; ignoring", name)
            return None
        mismatch = expected_version is not None and row[1] != expected_version
        if mismatch:
            log.warning("state %r: stored version %s != expected %s; "
                        "loading anyway (caller must handle the old shape)",
                        name, row[1], expected_version)
        return StateRecord(name=row[0], version=row[1], payload=row[2],
                           run_id=row[3], updated_at=row[4],
                           version_mismatch=mismatch)

    def list_states(self) -> list[dict]:
        rows = self._conn.execute(
            "SELECT name, version, run_id, updated_at FROM states"
            " ORDER BY name").fetchall()
        return [{"name": r[0], "version": r[1], "run_id": r[2],
                 "updated_at": r[3]} for r in rows]

    def delete_state(self, name: str) -> None:
        with self._conn:
            self._conn.execute("DELETE FROM states WHERE name=?", (name,))

    def close(self) -> None:
        self._conn.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
