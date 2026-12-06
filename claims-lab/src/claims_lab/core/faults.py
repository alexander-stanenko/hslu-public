"""Seeded fault injection for Lakeside Core: errors, lost responses, latency and a rate limit.

The same seed gives the same faults, call by call, so a run with faults can be repeated exactly. Each tool has its
own random sequence, so calling one tool more often does not change what happens to another.
"""
from __future__ import annotations

import random
import time
from dataclasses import dataclass


class CoreFault(RuntimeError):
    """Something went wrong in Lakeside Core."""


class ServiceUnavailable(CoreFault):
    """The call failed before anything happened. Safe to retry."""


class RateLimited(CoreFault):
    """Too many calls. Nothing happened; wait before trying again."""


class LostResponse(CoreFault):
    """The call timed out, but the action may have happened. Retrying can do it twice."""


@dataclass
class FaultPlan:
    error_rate: float = 0.0          # share of calls that fail before they act (ServiceUnavailable)
    lost_response_rate: float = 0.0  # share of calls that act, then lose the answer (LostResponse)
    latency_s: float = 0.0           # wait before each call
    rate_limit_after: int | None = None  # calls allowed in total; every later call raises RateLimited
    seed: int = 42


class Faults:
    def __init__(self, plan: FaultPlan):
        self.plan = plan
        self.calls = 0
        self._rngs: dict[tuple[str, str], random.Random] = {}

    def _draw(self, tool: str, phase: str) -> float:
        """The next number in this tool's sequence for this phase: depends only on (seed, tool, phase, k)."""
        key = (tool, phase)
        if key not in self._rngs:
            self._rngs[key] = random.Random(f"{self.plan.seed}:{tool}:{phase}")
        return self._rngs[key].random()

    def before(self, tool: str) -> None:
        """Call before the tool acts. May wait, or raise RateLimited or ServiceUnavailable."""
        if self.plan.latency_s:
            time.sleep(self.plan.latency_s)
        self.calls += 1
        if self.plan.rate_limit_after is not None and self.calls > self.plan.rate_limit_after:
            raise RateLimited(f"{tool}: rate limit reached, try again later.")
        if self._draw(tool, "before") < self.plan.error_rate:
            raise ServiceUnavailable(f"{tool}: Lakeside Core is unavailable (503).")

    def after(self, tool: str) -> None:
        """Call after the tool acted. May raise LostResponse: the action happened, the answer did not arrive."""
        if self._draw(tool, "after") < self.plan.lost_response_rate:
            raise LostResponse(f"{tool}: no response before the timeout. The action may have happened.")
