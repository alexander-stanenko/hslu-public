import json

from langchain.agents import create_agent
from langchain.agents.middleware import HumanInTheLoopMiddleware
from langchain_core.tools import tool
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command

from claims_lab.core.approvals import ApprovalQueue
from claims_lab.core.state import CoreState
from claims_lab.offline import OfflineChatModel

REQUEST = {"action_requests": [{"name": "pay_claim", "args": {"claim_id": "PKG-001", "amount": 650.0}}]}


def test_expire_turns_into_reject(tmp_path):
    q = ApprovalQueue(tmp_path / "q.db")
    q.add("PKG-001", REQUEST, deadline_s=60)
    assert q.expire(now=0) == []                      # the deadline is still ahead
    expired = q.expire(now=10**12)
    assert expired == [("PKG-001", {"type": "reject",
                                    "message": "No answer before the deadline: denied, refer to team lead."})]
    assert q.pending() == [] and q.expire(now=10**12) == []


def test_decided_items_never_expire(tmp_path):
    q = ApprovalQueue(tmp_path / "q.db")
    q.add("PKG-001", REQUEST, deadline_s=60)
    q.add("PKG-013", REQUEST, deadline_s=60)
    assert q.decide("PKG-001", {"type": "approve"}) == {"type": "approve"}
    assert [p["thread_id"] for p in q.pending()] == ["PKG-013"]
    assert [t for t, _ in q.expire(now=10**12)] == ["PKG-013"]


def test_pending_shows_request_and_deadline(tmp_path):
    q = ApprovalQueue(tmp_path / "q.db")
    q.add("PKG-001", REQUEST, deadline_s=60)
    p = q.pending()[0]
    assert p["request"] == REQUEST and p["deadline"] - p["requested_at"] == 60


def _agent(core, path):
    @tool
    def calc_payout(claim_id: str) -> str:
        """Payout for a claim."""
        return json.dumps({"claim_id": claim_id, "payout_chf": 650.0})

    @tool
    def pay_claim(claim_id: str, amount: float, idempotency_key: str | None = None) -> str:
        """Pay a claim."""
        return json.dumps(core.pay(claim_id, amount, idempotency_key))

    @tool
    def record_decision(claim_id: str, outcome: str, reason: str) -> str:
        """Record a decision."""
        return json.dumps(core.record_decision(claim_id, outcome, reason))

    saver = SqliteSaver.from_conn_string(str(path))
    return saver, [calc_payout, pay_claim, record_decision]


def test_resume_after_restart_does_not_repeat_payment(tmp_path):
    core, cp = CoreState(tmp_path / "core.db"), tmp_path / "checkpoints.db"
    config = {"configurable": {"thread_id": "PKG-001"}}
    hitl = [HumanInTheLoopMiddleware(interrupt_on={"pay_claim": True})]
    saver_cm, tools = _agent(core, cp)
    with saver_cm as saver:
        agent = create_agent(OfflineChatModel(), tools, checkpointer=saver, middleware=hitl)
        out = agent.invoke({"messages": [{"role": "user", "content": "Process claim PKG-001."}]}, config)
        assert "__interrupt__" in out and core.snapshot()["ledger"] == []
    saver_cm, tools = _agent(core, cp)                 # a new process: new saver on the same file, new agent
    with saver_cm as saver:
        agent = create_agent(OfflineChatModel(), tools, checkpointer=saver, middleware=hitl)
        agent.invoke(Command(resume={"decisions": [{"type": "approve"}]}), config)
    assert len(core.snapshot()["ledger"]) == 1 and len(core.snapshot()["decisions"]) == 1


def test_expired_card_is_a_recorded_referral(tmp_path):
    core = CoreState(tmp_path / "core.db")
    q = ApprovalQueue(tmp_path / "q.db")
    q.add("night1-PKG-001", REQUEST, deadline_s=60)
    q.expire(now=10**12, core=core)
    snap = core.snapshot()
    assert snap["ledger"] == []
    assert [(d["claim_id"], d["outcome"]) for d in snap["decisions"]] == [("PKG-001", "refer_adjuster")]
