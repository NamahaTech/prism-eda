"""Transactional single-writer project storage with durable undo and redo."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from .models import SCHEMA_VERSION


class ConflictError(ValueError):
    """An editor attempted to change an older project revision."""


class Store:
    def __init__(self, path: Path) -> None:
        self.path = path
        if not path.is_file():
            raise FileNotFoundError(path)
        with self.connect() as db:
            version = db.execute("PRAGMA user_version").fetchone()[0]
            if version != SCHEMA_VERSION:
                raise ValueError(f"Unsupported project schema {version}")

    @classmethod
    def create(cls, path: Path) -> Store:
        # Exclusive creation prevents accidentally replacing an existing project.
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb"):
            pass
        with sqlite3.connect(path) as db:
            db.executescript("""
                PRAGMA journal_mode=WAL;
                PRAGMA synchronous=FULL;
                CREATE TABLE records (
                    id TEXT PRIMARY KEY, kind TEXT NOT NULL,
                    episode_id TEXT NOT NULL, payload TEXT NOT NULL);
                CREATE INDEX records_episode ON records(episode_id, kind);
                CREATE TABLE history (
                    seq INTEGER PRIMARY KEY AUTOINCREMENT, changes TEXT NOT NULL);
                CREATE TABLE state (id INTEGER PRIMARY KEY, cursor INTEGER,
                                    revision INTEGER);
                INSERT INTO state VALUES (1, 0, 0);
                PRAGMA user_version=1;
            """)
        return cls(path)

    @contextmanager
    def connect(self, *, write: bool = False) -> Iterator[sqlite3.Connection]:
        db = sqlite3.connect(f"{self.path.as_uri()}?mode=rw", uri=True, timeout=10)
        try:
            db.execute("PRAGMA synchronous=FULL")
            if write:
                db.execute("BEGIN IMMEDIATE")
            else:
                db.execute("BEGIN")
            yield db
            db.commit()
        except BaseException:
            db.rollback()
            raise
        finally:
            db.close()

    @staticmethod
    def rows(
        db: sqlite3.Connection, kind: str | None = None, episode_id: str | None = None
    ) -> list[dict[str, Any]]:
        clauses, args = [], []
        if kind is not None:
            clauses.append("kind=?")
            args.append(kind)
        if episode_id is not None:
            clauses.append("episode_id=?")
            args.append(episode_id)
        query = "SELECT kind,payload FROM records"
        if clauses:
            query += " WHERE " + " AND ".join(clauses)
        return [
            {"type": k, **json.loads(p)}
            for k, p in db.execute(query + " ORDER BY id", args)
        ]

    @staticmethod
    def revision(db: sqlite3.Connection) -> int:
        return int(db.execute("SELECT revision FROM state").fetchone()[0])

    @staticmethod
    def check_revision(db: sqlite3.Connection, expected: int | None) -> None:
        if expected is not None and Store.revision(db) != expected:
            raise ConflictError("Project changed. Reload before applying this edit.")

    @staticmethod
    def apply(
        db: sqlite3.Connection, payload: dict[str, Any] | None, record_id: str
    ) -> None:
        if payload is None:
            db.execute("DELETE FROM records WHERE id=?", (record_id,))
        else:
            value = dict(payload)
            kind = value.pop("type")
            db.execute(
                "INSERT OR REPLACE INTO records VALUES (?,?,?,?)",
                (
                    record_id,
                    kind,
                    value.get("episode_id", record_id),
                    json.dumps(value, allow_nan=False, sort_keys=True),
                ),
            )

    @staticmethod
    def commit_changes(db: sqlite3.Connection, changes: list[dict[str, Any]]) -> None:
        cursor = db.execute("SELECT cursor FROM state").fetchone()[0]
        db.execute("DELETE FROM history WHERE seq>?", (cursor,))
        for change in changes:
            Store.apply(db, change["after"], change["id"])
        result = db.execute(
            "INSERT INTO history(changes) VALUES (?)",
            (json.dumps(changes, allow_nan=False),),
        )
        db.execute(
            "UPDATE state SET cursor=?, revision=revision+1", (result.lastrowid,)
        )

    def travel(self, redo: bool, expected: int | None = None) -> bool:
        with self.connect(write=True) as db:
            self.check_revision(db, expected)
            cursor = db.execute("SELECT cursor FROM state").fetchone()[0]
            if redo:
                row = db.execute(
                    "SELECT seq,changes FROM history WHERE seq>? ORDER BY seq LIMIT 1",
                    (cursor,),
                ).fetchone()
            else:
                row = db.execute(
                    "SELECT seq,changes FROM history WHERE seq=?", (cursor,)
                ).fetchone()
            if row is None:
                return False
            changes = json.loads(row[1])
            for change in changes if redo else reversed(changes):
                self.apply(db, change["after" if redo else "before"], change["id"])
            previous = db.execute(
                "SELECT COALESCE(MAX(seq),0) FROM history WHERE seq<?", (cursor,)
            ).fetchone()[0]
            db.execute(
                "UPDATE state SET cursor=?, revision=revision+1",
                (row[0] if redo else previous,),
            )
            return True
