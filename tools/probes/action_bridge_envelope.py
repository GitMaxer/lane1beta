"""Offline first-passage bounds for a single noisy affine action accumulator.

This is a numerical research instrument, not an organism step or scheduler.
See docs/archive/WAVE40_ACTION_ADMISSION_AND_BRIDGE.md for the model assumptions.
"""
from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class CrossingEnvelope:
    lower: float
    upper: float
    secant: float
    curvature_bound: float
    barrier_error: float
    brownian_time: float


def _linear_crossing(gap0: float, gap1: float, noise: float) -> float:
    # Reflection principle for a Brownian bridge below an affine barrier.
    if gap0 <= 0.0 or gap1 <= 0.0:
        return 1.0
    # Log-domain product avoids inf*0 when positive endpoint gaps have
    # drastically different scales. This is floating-point, not interval math.
    log_exponent = math.log(2.0) + math.log(gap0) + math.log(gap1) - 2.0 * math.log(noise)
    if log_exponent > math.log(745.0):
        return 0.0
    return math.exp(-math.exp(log_exponent))


def conditional_crossing_envelope(*, start: float, end: float, threshold: float,
                                  duration_s: float, sigma: float,
                                  leak_rate: float, drift_max: float,
                                  gpi_rate: float) -> CrossingEnvelope:
    """Bound P(hit continuous barrier | observed endpoints), not native decisions.

    Assumes one eligible independent accumulator, fixed threshold and input,
    dX=(mu(t)-lambda*X)dt+sigma*dW, 0<=mu<=drift_max, and |mu'|<=drift_max*gpi_rate.
    These conditions hold for the unclipped affine pathway with fixed input
    and valid unit-bounded GPe/STN/GPi initial state. No holds, sleeps,
    interventions, feedback, route switches, or changing evidence inside interval.
    """
    values = (start, end, threshold, duration_s, sigma, leak_rate, drift_max, gpi_rate)
    if not all(math.isfinite(v) for v in values):
        raise ValueError("finite inputs required")
    if duration_s <= 0.0 or sigma <= 0.0 or min(leak_rate, drift_max, gpi_rate) < 0.0:
        raise ValueError("positive duration/sigma and nonnegative rates required")
    scaled = leak_rate * duration_s
    if not math.isfinite(scaled) or scaled > 100.0:
        raise ValueError("outside numerical certificate interval")
    e = math.exp(scaled)
    q = duration_s if scaled == 0.0 else duration_s * math.expm1(2.0 * scaled) / (2.0 * scaled)
    m = leak_rate * max(abs(leak_rate * threshold), abs(leak_rate * threshold - drift_max)) + drift_max * gpi_rate
    # Linear interpolation of a twice differentiable function, uniform bound.
    delta = m * q * q / 8.0
    noise = sigma * math.sqrt(q)
    gap0, gap1 = threshold - start, e * (threshold - end)
    if not all(math.isfinite(v) for v in (q, m, delta, noise, gap0, gap1)) or noise <= 0.0:
        raise ValueError("outside finite certificate geometry")
    if gap0 <= 0.0 or gap1 <= 0.0:
        return CrossingEnvelope(1., 1., 1., m, delta, q)
    # The upper shifted barrier implies a subset of crossing trajectories;
    # the lower shifted barrier implies a superset. No sampling is needed.
    lower = _linear_crossing(gap0 + delta, gap1 + delta, noise)
    upper = _linear_crossing(gap0 - delta, gap1 - delta, noise)
    secant = _linear_crossing(gap0, gap1, noise)
    return CrossingEnvelope(lower, upper, secant, m, delta, q)
