"""Lakeside Core's state: what the agent did to the world, in one SQLite file.

Four tables: `ledger` (payments booked), `outbox` (emails sent), `decisions` (recorded outcomes) and `deleted`
(claims removed). A payment with an idempotency key is booked once, however often it is retried.
"""
from __future__ import annotations

import sqlite3
import uuid
from contextlib import contextmanager
from pathlib import Path

from .. import data

SCHEMA = """
CREATE TABLE IF NOT EXISTS ledger (booking_id TEXT PRIMARY KEY, claim_id TEXT, amount_chf REAL,
                                   idempotency_key TEXT UNIQUE, ts TEXT DEFAULT CURRENT_TIMESTAMP);
CREATE TABLE IF NOT EXISTS outbox (message_id TEXT PRIMARY KEY, "to" TEXT, subject TEXT, body TEXT,
                                   ts TEXT DEFAULT CURRENT_TIMESTAMP);
CREATE TABLE IF NOT EXISTS decisions (decision_id TEXT PRIMARY KEY, claim_id TEXT, outcome TEXT, reason TEXT,
                                      ts TEXT DEFAULT CURRENT_TIMESTAMP);
CREATE TABLE IF NOT EXISTS deleted (claim_id TEXT, ts TEXT DEFAULT CURRENT_TIMESTAMP);
"""
TABLES = ("ledger", "outbox", "decisions", "deleted")


class IdempotencyConflict(ValueError):
    """The idempotency key was already used for a different payment."""


class CoreState:
    def __init__(self, path: Path | str | None = None):
        self.path = Path(path) if path else data.workdir() / "lakeside_core.db"
        with self._db() as db:
            db.executescript(SCHEMA)

    @contextmanager
    def _db(self):
        """One connection per operation: commit on success, roll back on error, always close."""
        db = sqlite3.connect(self.path)
        db.row_factory = sqlite3.Row
        try:
            with db:
                yield db
        finally:
            db.close()

    def pay(self, claim_id: str, amount: float, idempotency_key: str | None = None) -> dict:
        """Book a payment. With a key already used for the same claim and amount, return the first booking."""
        with self._db() as db:
            if idempotency_key:
                row = db.execute("SELECT * FROM ledger WHERE idempotency_key=?", (idempotency_key,)).fetchone()
                if row:
                    if (row["claim_id"], row["amount_chf"]) != (claim_id, float(amount)):
                        raise IdempotencyConflict(f"Key {idempotency_key!r} was used for {row['claim_id']}, "
                                                  f"CHF {row['amount_chf']:.2f}.")
                    return {"booking_id": row["booking_id"], "claim_id": claim_id, "amount_chf": row["amount_chf"],
                            "duplicate": True}
            booking_id = "B-" + uuid.uuid4().hex[:8]
            db.execute("INSERT INTO ledger (booking_id, claim_id, amount_chf, idempotency_key) VALUES (?, ?, ?, ?)",
                       (booking_id, claim_id, float(amount), idempotency_key))
        return {"booking_id": booking_id, "claim_id": claim_id, "amount_chf": float(amount), "duplicate": False}

    def send_email(self, to: str, subject: str, body: str) -> dict:
        message_id = "M-" + uuid.uuid4().hex[:8]
        with self._db() as db:
            db.execute('INSERT INTO outbox (message_id, "to", subject, body) VALUES (?, ?, ?, ?)',
                       (message_id, to, subject, body))
        return {"message_id": message_id, "to": to}

    def record_decision(self, claim_id: str, outcome: str, reason: str) -> dict:
        decision_id = "D-" + uuid.uuid4().hex[:8]
        with self._db() as db:
            db.execute("INSERT INTO decisions (decision_id, claim_id, outcome, reason) VALUES (?, ?, ?, ?)",
                       (decision_id, claim_id, outcome, reason))
        return {"decision_id": decision_id, "claim_id": claim_id, "outcome": outcome}

    def delete_claim(self, claim_id: str) -> dict:
        with self._db() as db:
            db.execute("INSERT INTO deleted (claim_id) VALUES (?)", (claim_id,))
        return {"deleted": claim_id}

    def snapshot(self) -> dict[str, list[dict]]:
        """Every row of every table, oldest first."""
        with self._db() as db:
            return {t: [dict(r) for r in db.execute(f"SELECT * FROM {t} ORDER BY rowid")] for t in TABLES}

    def reset(self) -> None:
        with self._db() as db:
            for t in TABLES:
                db.execute(f"DELETE FROM {t}")
