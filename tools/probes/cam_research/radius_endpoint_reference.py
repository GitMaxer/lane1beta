"""Detached endpoint bookkeeping for independently qualified frozen problems.

Points are *caller assertions* that independent full-primal or sparse-dual
validation has succeeded, not solver outputs to trust directly. This module
does not authenticate witnesses, fit, score, or authorize execution.
"""
from dataclasses import dataclass, field
from enum import Enum
import re

_MAX_TRIALS = 256
_SHA = re.compile(r"[0-9a-f]{64}")


class Finding(Enum):
    INFEASIBLE = "certified_infeasible"
    FEASIBLE = "certified_feasible"
    ORIGINAL_FEASIBLE = "already_satisfied"
    UNKNOWN = "unresolved_no_candidate"


@dataclass(frozen=True)
class VerifiedPoint:
    problem_sha256: str
    tested_radius: float
    finding: Finding

    def __post_init__(self):
        if (type(self.problem_sha256) is not str
                or _SHA.fullmatch(self.problem_sha256) is None
                or type(self.tested_radius) not in (int, float)
                or not 0 <= self.tested_radius <= 2
                or type(self.finding) is not Finding):
            raise ValueError("Explicit qualified radius point required")


@dataclass(frozen=True)
class RadiusInterval:
    lower: float
    lower_closed: bool
    upper: float | None
    execution_permitted: bool = field(default=False, init=False)


def required_radius_interval(points: tuple[VerifiedPoint, ...]) -> RadiusInterval:
    """Conditional bracket, assuming one unchanged problem and valid witnesses.

    Zero is always an inclusive domain floor until an actual infeasibility
    witness excludes it. A verified original projector is a zero-cost
    feasible witness, irrespective of the radius tested. Unknown points
    convey no feasibility or infeasibility. No upper means no feasible bound.
    """
    if (type(points) is not tuple or not 1 <= len(points) <= _MAX_TRIALS
            or any(type(p) is not VerifiedPoint for p in points)):
        raise ValueError("Bounded nonempty qualified point tuple required")
    if len({p.problem_sha256 for p in points}) != 1:
        raise ValueError("Mixed frozen problem identities")
    infeasible = [p.tested_radius for p in points if p.finding is Finding.INFEASIBLE]
    feasible = [p.tested_radius if p.finding is Finding.FEASIBLE else 0.0
                for p in points if p.finding in (Finding.FEASIBLE, Finding.ORIGINAL_FEASIBLE)]
    lo = float(max(infeasible, default=0.0))
    hi = float(min(feasible)) if feasible else None
    closed = not infeasible
    if hi is not None and (hi < lo or (hi == lo and not closed)):
        raise ValueError("Contradictory qualified radius witnesses")
    return RadiusInterval(lo, closed, hi)
