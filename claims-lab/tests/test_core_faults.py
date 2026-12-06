import time

import pytest

from claims_lab.core.faults import CoreFault, FaultPlan, Faults, LostResponse, RateLimited
from claims_lab.core.state import CoreState


def test_same_seed_same_sequence():
    def run():
        f, out = Faults(FaultPlan(error_rate=0.3, seed=7)), []
        for _ in range(20):
            try:
                f.before("pay_claim")
                out.append("ok")
            except CoreFault as e:
                out.append(type(e).__name__)
        return out
    assert run() == run() and "ServiceUnavailable" in run()


def test_other_tool_does_not_shift_sequence():
    a, b = Faults(FaultPlan(error_rate=0.5, seed=1)), Faults(FaultPlan(error_rate=0.5, seed=1))
    for _ in range(5):
        try:
            b.before("get_claim")
        except CoreFault:
            pass

    def seq(f):
        out = []
        for _ in range(10):
            try:
                f.before("pay_claim")
                out.append(0)
            except CoreFault:
                out.append(1)
        return out
    assert seq(a) == seq(b)


def test_lost_response_after_booking(tmp_path):
    s, f = CoreState(tmp_path / "c.db"), Faults(FaultPlan(lost_response_rate=1.0))
    s.pay("PKG-003", 100.0)
    with pytest.raises(LostResponse):
        f.after("pay_claim")
    assert len(s.snapshot()["ledger"]) == 1


def test_rate_limit_after_n_calls():
    f = Faults(FaultPlan(rate_limit_after=3))
    for _ in range(3):
        f.before("get_claim")
    with pytest.raises(RateLimited):
        f.before("get_claim")


def test_latency_and_no_faults_by_default():
    f = Faults(FaultPlan(latency_s=0.05))
    t = time.perf_counter()
    for _ in range(3):
        f.before("get_claim")
        f.after("get_claim")
    assert time.perf_counter() - t >= 0.15
