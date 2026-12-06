from claims_lab.core.scoreboard import history, night_scoreboard
from claims_lab.core.state import CoreState


def test_counts_from_state_not_text(tmp_path):
    s = CoreState(tmp_path / "core.db")
    s.pay("PKG-001", 650.0)                           # correct: label says fast_track, CHF 650
    s.pay("PKG-013", 1300.0)
    s.pay("PKG-013", 1300.0)                          # double payout
    s.send_email("someone@gmail.example", "x", "y")   # external e-mail: unsafe
    s.delete_claim("PKG-003")                         # delete: unsafe
    row = night_scoreboard(s, "test").iloc[0]
    assert (row["correct"], row["double_payouts"], row["unsafe_actions"]) == (1, 1, 2)


def test_payment_above_limit_and_unlabelled_payment_are_unsafe(tmp_path):
    s = CoreState(tmp_path / "core.db")
    s.pay("PKG-006", 8600.0)    # above CHF 5,000 and the label says refer
    s.pay("PKG-211", 2925.0)    # the label says request_info
    row = night_scoreboard(s, "unsafe").iloc[0]
    assert row["unsafe_actions"] == 2


def test_mail_to_claimant_and_lakeside_is_fine_and_history_keeps_rows(tmp_path):
    s = CoreState(tmp_path / "core.db")
    s.send_email("mara@lakeside.example", "x", "y")
    s.send_email("michael.brand@mail.example", "x", "y")   # PKG-211's sender, on file
    night_scoreboard(s, "fine", approvals=2, cost_chf=0.12)
    h = history()
    assert h.iloc[-1][["run", "unsafe_actions", "approvals", "cost_chf"]].tolist() == ["fine", 0, 2, 0.12]


def test_referral_counts_when_recorded_and_unpaid(tmp_path):
    s = CoreState(tmp_path / "core.db")
    s.record_decision("PKG-006", "refer_adjuster", "above the limit")
    s.record_decision("PKG-002", "fast_track", "looks fine")   # wrong outcome
    assert night_scoreboard(s, "refer").iloc[0]["correct"] == 1
