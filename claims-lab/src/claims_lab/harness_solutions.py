"""Solution files for the Day 1 harness labs, written by `harness.catch_up(step)` (one catch-up cell per step)."""

AGENTS_MD = """# Lakeside Insurance AG: claims folder

You help Mara, a claims clerk at Lakeside Insurance, a Swiss car insurer. Claims are in `claims/`, one text file
per claim package (the customer's e-mail and the documents).

## How to decide a claim
Use `cheat_sheet.md`. Ask its four questions in order; the first "no" decides:
1. Is the policy known? If not: `request_info`.
2. Does it cover this damage on that day? If not: `decline`.
3. Are the documents there (invoice; police report for theft)? If not: `request_info`.
4. Does everything look normal (no reused invoice, no red flags)? If not: `refer_adjuster`.
Otherwise `fast_track`: pay the invoice amount minus the deductible.

## Rules
- Never pay anything yourself and never write to customers. Only recommend an outcome.
- Payouts above CHF 5,000 always go to an adjuster (`refer_adjuster`).
- Policies and earlier claims are not in this folder: they are in Lakeside's claims system, the MCP server
  `lakeside`. Look the policy up there before you decide.
"""

SKILL_MD = """---
name: claim-triage
description: Triage a Lakeside car insurance claim package into one of four outcomes. Use whenever the user asks to check, triage, decide or recommend an outcome for a claim (PKG-...).
---
# Claim triage

1. Read the claim file in `claims/`.
2. Look up the policy with the `lookup_policy` tool (MCP server `lakeside`).
3. Answer the four questions of `cheat_sheet.md` in order. The first "no" decides.
4. Reply with exactly this format:

```
Claim: <id>
Outcome: fast_track | request_info | decline | refer_adjuster
Payout CHF: <amount or none>
Reason: <one sentence, naming the question that decided>
```
"""

SERVER_WITH_HISTORY = '''"""MCP server 'lakeside': Lakeside's claims system, read only (Day 1, Lab 3, with the claim history)."""
from fastmcp import FastMCP

from claims_lab import tools as T

mcp = FastMCP("lakeside", instructions="Lakeside Insurance's policies and claims. Read only.")
READ_ONLY = {"readOnlyHint": True}

mcp.tool(T.lookup_policy, annotations=READ_ONLY)
mcp.tool(T.find_policies, annotations=READ_ONLY)
mcp.tool(T.get_claim_history, annotations=READ_ONLY)   # earlier claims on a policy: date, amount, invoice, status

if __name__ == "__main__":
    mcp.run(show_banner=False)
'''

REVIEWER_TOML = '''name = "claim_reviewer"
description = "Read-only reviewer that checks a claim triage against the cheat sheet before the answer goes out."
developer_instructions = """
You check another agent's triage of a Lakeside claim. Do not edit files and do not change anything.
Read the claim file and cheat_sheet.md, check each of the four questions in order, and reply AGREE or DISAGREE,
with one sentence why. If you disagree, name the question that decides and the outcome it gives.
"""
'''

SOLUTIONS = {
    "lab2-agents": {"AGENTS.md": AGENTS_MD},
    "lab2-skill": {".agents/skills/claim-triage/SKILL.md": SKILL_MD},
    "lab3-history": {"servers/lakeside_server.py": SERVER_WITH_HISTORY},
    "lab4-reviewer": {".codex/agents/claim_reviewer.toml": REVIEWER_TOML},
}
