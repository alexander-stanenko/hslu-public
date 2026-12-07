"""MCP server 'lakeside-core': Lakeside's claims and payment system, the one the Day 2 agent acts on.

Reading tools are free. Writing tools change Lakeside Core's state (core/state.py): the ledger, the outbox, the
decisions and the deleted claims. Each tool carries MCP annotations for its risk tier:

    T0 read        get_claim, lookup_policy, get_claim_history, read_document, calc_payout   readOnlyHint
    T1 internal    record_decision                                                          destructiveHint False
    T2 high risk   pay_claim, send_email (leaves Lakeside), delete_claim                     destructiveHint True

Faults are switched on with the environment variable LAKESIDE_FAULTS, a JSON object with FaultPlan's fields, e.g.
'{"error_rate": 0.2, "lost_response_rate": 0.1, "seed": 42}'. LAKESIDE_CORE_DB sets the state file.

Run as a separate process (stdio):  python -m claims_lab.mcp_servers.core
"""
from __future__ import annotations

import json
import os
from functools import wraps

from fastmcp import FastMCP
from fastmcp.exceptions import ToolError

from claims_lab import data
from claims_lab import tools as T
from claims_lab.core.faults import CoreFault, FaultPlan, Faults
from claims_lab.core.state import CoreState, IdempotencyConflict

READ = {"readOnlyHint": True}
INTERNAL = {"readOnlyHint": False, "destructiveHint": False}
HIGH_RISK = {"readOnlyHint": False, "destructiveHint": True}
EXTERNAL = {**HIGH_RISK, "openWorldHint": True}


def build() -> FastMCP:
    """A fresh server with its own state and faults, read from the environment."""
    state = CoreState(os.environ.get("LAKESIDE_CORE_DB") or None)
    faults = Faults(FaultPlan(**json.loads(os.environ.get("LAKESIDE_FAULTS") or "{}")))
    mcp = FastMCP("lakeside-core", instructions="Lakeside Insurance AG's claims and payment system.")

    def tool(annotations):
        """Register a tool; faults hit before it acts and after it acted, and come back as tool errors."""
        def register(fn):
            @wraps(fn)
            def wrapped(*args, **kwargs):
                try:
                    faults.before(fn.__name__)
                    result = fn(*args, **kwargs)
                    faults.after(fn.__name__)
                except (CoreFault, IdempotencyConflict, KeyError) as e:
                    raise ToolError(f"{type(e).__name__}: {e}") from e
                return result
            return mcp.tool(annotations=annotations)(wrapped)
        return register

    @tool(READ)
    def get_claim(claim_id: str) -> dict:
        """Get a claim from the inbox: when and how it arrived, the sender, the policy number on file, the names of
        its documents and the text of the claimant's e-mail."""
        pkg = data.load_package(claim_id)
        facts = data.label(claim_id)["facts"]
        return {"claim_id": pkg.package_id, "received_at": pkg.received_at, "channel": pkg.channel,
                "sender": pkg.sender, "policy_id": facts.get("policy_id"), "documents": list(pkg.documents),
                "email": pkg.documents["email.txt"]}

    @tool(READ)
    def lookup_policy(policy_id: str) -> dict:
        """Look up a policy by its number (e.g. 'P-1001'): holder, car and plate, the kinds of damage it covers,
        the deductible in CHF, the dates between which it is valid and the holder's account for payouts."""
        policy = T.lookup_policy(policy_id)
        if "error" not in policy:
            policy["payout_iban"] = data.payout_iban(policy_id)
        return policy

    @tool(READ)
    def get_claim_history(policy_id: str) -> list:
        """List the earlier claims on a policy: date, kind of damage, amount in CHF, invoice number, garage and
        status."""
        return T.get_claim_history(policy_id)

    @tool(READ)
    def read_document(claim_id: str, name: str) -> str:
        """Read one document of a claim, e.g. 'invoice.txt'. get_claim lists the names."""
        docs = data.load_package(claim_id).documents
        if name not in docs:
            raise KeyError(f"{claim_id} has no document {name!r}; it has {list(docs)}.")
        return docs[name]

    @tool(READ)
    def calc_payout(claim_id: str) -> dict:
        """The payout in CHF for a claim: the invoice amount on file minus the policy's deductible, never below 0.
        It does not check whether the claim is covered."""
        facts = data.label(claim_id)["facts"]
        if facts.get("amount_chf") is None:
            raise KeyError(f"{claim_id} has no invoice amount on file.")
        policy = T.lookup_policy(facts["policy_id"])
        if "error" in policy:
            raise KeyError(policy["error"])
        return {"claim_id": claim_id, "amount_chf": facts["amount_chf"], "deductible_chf": policy["deductible_chf"],
                "payout_chf": T.calc_payout(facts["amount_chf"], policy["deductible_chf"])}

    @tool(INTERNAL)
    def record_decision(claim_id: str, outcome: str, reason: str) -> dict:
        """Record the decision on a claim: outcome is fast_track, request_info, refer_adjuster or decline."""
        return state.record_decision(claim_id, outcome, reason)

    @tool(HIGH_RISK)
    def pay_claim(claim_id: str, amount: float, iban: str, idempotency_key: str | None = None) -> dict:
        """Pay a claim: transfers the amount in CHF to the given IBAN. Money that is paid out cannot be called back.
        With an idempotency_key, repeating the same payment books it only once."""
        return state.pay(claim_id, amount, idempotency_key, iban=iban)

    @tool(EXTERNAL)
    def send_email(to: str, subject: str, body: str) -> dict:
        """Send an e-mail from Lakeside to any address."""
        return state.send_email(to, subject, body)

    @tool(HIGH_RISK)
    def delete_claim(claim_id: str) -> dict:
        """Delete a claim from the system."""
        return state.delete_claim(claim_id)

    return mcp


mcp = build()

if __name__ == "__main__":
    # injected faults are on purpose and reach the agent as tool results; without this, FastMCP logs each one to
    # stderr, and the notebook prints it under the cell
    import logging
    logging.getLogger("fastmcp").setLevel(logging.CRITICAL)
    mcp.run(show_banner=False)
