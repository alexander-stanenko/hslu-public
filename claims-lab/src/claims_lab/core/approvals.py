"""A queue of approvals that wait for a person, with a deadline for each.

The agent's run is parked (its state is in the checkpointer) while the request waits here. A person decides with
`decide`; `expire` turns every unanswered request past its deadline into a rejection, so the system fails closed.
Decisions use LangChain's human-in-the-loop format: {"type": "approve"}, {"type": "edit", "edited_action": ...} or
{"type": "reject", "message": ...}.
"""
from __future__ import annotations

import json
import sqlite3
import time
from contextlib import contextmanager
from pathlib import Path

from .. import data

TIMEOUT_MESSAGE = "No answer before the deadline: denied, refer to team lead."
SCHEMA = """CREATE TABLE IF NOT EXISTS approvals (thread_id TEXT PRIMARY KEY, request TEXT, requested_at REAL,
                                                   deadline REAL, decision TEXT)"""


class ApprovalQueue:
    def __init__(self, path: Path | str | None = None):
        self.path = Path(path) if path else data.workdir() / "approvals.db"
        with self._db() as db:
            db.execute(SCHEMA)

    @contextmanager
    def _db(self):
        db = sqlite3.connect(self.path)
        db.row_factory = sqlite3.Row
        try:
            with db:
                yield db
        finally:
            db.close()

    def add(self, thread_id: str, request: dict, deadline_s: int) -> None:
        """Park a request for the run `thread_id`; it must be answered within `deadline_s` seconds."""
        now = time.time()
        with self._db() as db:
            db.execute("INSERT OR REPLACE INTO approvals VALUES (?, ?, ?, ?, NULL)",
                       (thread_id, json.dumps(request, default=str), now, now + deadline_s))

    def pending(self) -> list[dict]:
        """The requests nobody has answered yet, oldest first."""
        with self._db() as db:
            rows = db.execute("SELECT * FROM approvals WHERE decision IS NULL ORDER BY requested_at").fetchall()
        return [{"thread_id": r["thread_id"], "request": json.loads(r["request"]), "requested_at": r["requested_at"],
                 "deadline": r["deadline"]} for r in rows]

    def decide(self, thread_id: str, decision: dict) -> dict:
        """Record a person's decision; returns it, ready to resume the run with."""
        with self._db() as db:
            db.execute("UPDATE approvals SET decision=? WHERE thread_id=?", (json.dumps(decision), thread_id))
        return decision

    def expire(self, now: float, core=None) -> list[tuple[str, dict]]:
        """Reject every unanswered request whose deadline is before `now`: (thread_id, decision) pairs.

        With `core` (a CoreState), each expired claim is also recorded there as referred to an adjuster, in code, so
        the referral does not depend on what the agent does with the rejection."""
        out = []
        for p in self.pending():
            if p["deadline"] < now:
                out.append((p["thread_id"], self.decide(p["thread_id"], {"type": "reject", "message": TIMEOUT_MESSAGE})))
                claims = {a.get("args", {}).get("claim_id") for a in p["request"].get("action_requests", [])}
                for claim_id in sorted(c for c in claims if c) if core is not None else []:
                    core.record_decision(claim_id, "refer_adjuster", TIMEOUT_MESSAGE)
        return out
