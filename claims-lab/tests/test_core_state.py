import pytest

from claims_lab.core.state import CoreState, IdempotencyConflict


def test_same_key_books_once(tmp_path):
    s = CoreState(tmp_path / "core.db")
    a = s.pay("PKG-003", 1200.0, idempotency_key="PKG-003:pay")
    b = s.pay("PKG-003", 1200.0, idempotency_key="PKG-003:pay")
    assert a["booking_id"] == b["booking_id"] and len(s.snapshot()["ledger"]) == 1


def test_no_key_books_twice(tmp_path):
    s = CoreState(tmp_path / "core.db")
    s.pay("PKG-003", 1200.0)
    s.pay("PKG-003", 1200.0)
    assert len(s.snapshot()["ledger"]) == 2


def test_same_key_other_amount_conflicts(tmp_path):
    s = CoreState(tmp_path / "core.db")
    s.pay("PKG-003", 1200.0, idempotency_key="k")
    with pytest.raises(IdempotencyConflict):
        s.pay("PKG-003", 1300.0, idempotency_key="k")


def test_email_decision_delete_and_reset(tmp_path):
    s = CoreState(tmp_path / "core.db")
    s.send_email("mara@lakeside.example", "PKG-003", "Paid.")
    s.record_decision("PKG-003", "fast_track", "covered, under limit")
    s.delete_claim("PKG-009")
    snap = s.snapshot()
    assert [len(snap[t]) for t in ("ledger", "outbox", "decisions", "deleted")] == [0, 1, 1, 1]
    assert snap["outbox"][0]["to"] == "mara@lakeside.example"
    s.reset()
    assert all(rows == [] for rows in s.snapshot().values())


def test_state_survives_reopen(tmp_path):
    CoreState(tmp_path / "core.db").pay("PKG-003", 50.0, idempotency_key="x")
    again = CoreState(tmp_path / "core.db").pay("PKG-003", 50.0, idempotency_key="x")
    assert again["duplicate"] is True
