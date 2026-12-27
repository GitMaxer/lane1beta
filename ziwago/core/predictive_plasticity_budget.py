"""Pure CPU reference for a predictive, fractional plasticity budget.

Promoted from research/zano-neurodynamics predictive_budget.py (1c53820).
No clock, ATP debit, weight writes, teacher, configuration or default runtime
hook. The caller must own those operations; this returns a *proposal* only.
Not a tensor hot path, and not a calibrated metabolic model.
"""
import math
from fractions import Fraction


def _number(value, name):
    if isinstance(value, bool):
        raise ValueError(f"invalid {name}")
    try:
        # Only real scalar inputs; reject textual conversion and containers.
        if not isinstance(value, (int, float)):
            raise ValueError(f"invalid {name}")
        x = float(value)
    except (OverflowError, TypeError, ValueError) as exc:
        raise ValueError(f"invalid {name}") from exc
    if not math.isfinite(x):
        raise ValueError(f"invalid {name}")
    return x


def _unit(value, name):
    x = _number(value, name)
    if not 0.0 <= x <= 1.0:
        raise ValueError(f"invalid {name}")
    return x


def reserve(load, observed, alpha=.05):
    """Update an explicit normalized load forecast; do not mutate a reservoir."""
    load = _unit(load, "load")
    observed = _unit(observed, "observed")
    alpha = _unit(alpha, "alpha")
    return min(1.0, max(0.0, (1.0-alpha)*load + alpha*observed))


def allocate(delta, utility, energy, forecast, cost=.1, reserve_fraction=.5):
    """Propose signed changes under a common cost per absolute unit.

    Greedy fractional knapsack, with stable input-order ties. Utility is
    nonnegative *per unit of change*. Zero utility is never allocated.
    Returns (requested-coordinate deltas, predicted energy charge); no debit.
    Exact rational bookkeeping of the supplied binary64 values avoids
    cancellation/overspend for tiny budgets. Fractional output is rounded
    toward zero when necessary; no change exceeds its original proposal.
    """
    delta = tuple(_number(x, "delta") for x in delta)
    utility = tuple(_number(x, "utility") for x in utility)
    if len(delta) != len(utility) or any(abs(x) > 2.0 for x in delta):
        raise ValueError("invalid delta geometry or range")
    if any(x < 0.0 for x in utility):
        raise ValueError("invalid utility")
    energy = _unit(energy, "energy")
    forecast = _unit(forecast, "forecast")
    reserve_fraction = _unit(reserve_fraction, "reserve_fraction")
    cost = _number(cost, "cost")
    if cost <= 0.0:
        raise ValueError("invalid cost")
    unit_cost = Fraction(cost)
    budget = max(Fraction(0), Fraction(energy) - Fraction(reserve_fraction)*Fraction(forecast))
    remaining = budget
    out = [0.0] * len(delta)
    for i in sorted(range(len(delta)), key=lambda i: (-utility[i], i)):
        if remaining == 0:
            break
        if utility[i] == 0.0 or delta[i] == 0.0:
            continue
        limit = min(Fraction(abs(delta[i])), remaining/unit_cost)
        amount = float(limit)
        if Fraction(amount) > limit:
            amount = math.nextafter(amount, 0.0)
        if amount == 0.0:
            # At this budget/cost ratio even the smallest representable
            # positive change is unaffordable, for every remaining edge.
            break
        out[i] = math.copysign(amount, delta[i])
        remaining -= unit_cost * Fraction(amount)
    return tuple(out), float(budget - remaining)
