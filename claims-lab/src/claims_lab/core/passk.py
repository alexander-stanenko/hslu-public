"""Reliability over repeats: pass@1 and pass^k (as in tau-bench).

pass@1 is the share of single runs that succeed. pass^k is the share of tasks that succeed in all k runs: what a
company gets from an agent that runs the same task every night.
"""
from __future__ import annotations


def pass_at_k(results: dict[str, list[bool]]) -> dict[str, float]:
    """results maps each task (e.g. a claim) to the outcomes of its k runs."""
    runs = [ok for outcomes in results.values() for ok in outcomes]
    return {"pass@1": round(sum(runs) / len(runs), 3) if runs else 0.0,
            "pass^k": round(sum(all(o) for o in results.values()) / len(results), 3) if results else 0.0}
