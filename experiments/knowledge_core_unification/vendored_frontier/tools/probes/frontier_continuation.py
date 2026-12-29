"""03.3.6 controlled plasticity and input geometry. No output scoring here."""
from __future__ import annotations

import math

import numpy as np

from tools.probes.frontier_episode_panel import lessons, panel
from tools.probes.frontier_role_space import rows

SEEDS = (1910, 1911, 1912)
CONDITIONS = ("reference", "credit", "focus", "combined", "recovery")
ARMS = ("stock", "bound", "quiet", "roll", "hold")


def _check(mode, pos):
    if mode not in CONDITIONS or type(pos) is not int or pos not in (0, 1, 2):
        raise ValueError("invalid mode or position")


def multiplier(mode, pos, *, stop):
    """Teaching only. Equal numbers of stops and words at position one."""
    _check(mode, pos)
    if type(stop) is not bool:
        raise ValueError("teacher stop must be boolean")
    if pos == 1 and mode in ("credit", "combined", "recovery"):
        return .5 if stop else 1.5
    return 1.


def focus(mode, pos, mixed, query):
    """Rotate the analog mixture before temporal encoding on the second decision."""
    _check(mode, pos)
    if pos != 1 or mode not in ("focus", "combined", "recovery"):
        return None
    m, q = rows([mixed, query])
    # At most asin(1/4) from q. Keep the native mixture as a residual.
    return math.hypot(*mixed)*rows(m+4*q)


def phase(arm, pos, query, pause):
    """The controller has two phases. Test release, persistence and cue dependence."""
    if arm not in ARMS or type(pos) is not int or pos not in (0, 1, 2):
        raise ValueError("invalid instruction phase")
    if arm == "stock" or pos == 0:
        return None
    if (pos == 2 and arm != "hold") or (pos == 1 and arm == "quiet"):
        return math.hypot(*query)*rows(pause)
    if pos == 1 and arm == "roll":
        return np.roll(query, 1)
    return None


def blocks():
    lex = list(lessons())
    tests = [t for t in panel() if t.task != "relation" or int(t.key[-1]) == (int(t.source)+1)%3]
    yield "raw", "stock", lex
    yield "before", "bound", lex
    for arm in ARMS:
        yield arm, arm, tests if arm in ("stock", "bound") else [t for t in tests if t.task == "two"]
    yield "after", "bound", lex


SIZE = sum(len(ts) for _, _, ts in blocks())
