"""Wave-local, receipt-driven paired TRAIN credit memory (experimental).

A previous live opposite read is a mixed-time witness, never a same-state
counterfactual. Debt is a bounded scalar of actual rounded residuals, not an
accumulated gradient or an additional weight budget.
"""
from __future__ import annotations
import math
import torch


class PairMemory:
    def __init__(self):
        self._reads = {}
        self._debt = {}
        self._last = {}
        self._visits = {}

    def prepare(self, key, sign, tick, fallback, strength):
        if sign not in (-1, 1) or type(tick) is not int or tick < 0 or not 0 <= strength <= 1:
            raise ValueError('Invalid pair memory request')
        if tick <= self._last.get(key, -1):
            raise ValueError('Pair visits must be chronological')
        prev = self._reads.get((key, -sign))
        partner, age = (fallback, None) if prev is None else (prev[0].clone(), tick-prev[1])
        debt = self._debt.get(key, 0.)
        share = strength + (1.-strength)*.8*debt
        return partner, dict(visit=self._visits.get(key, 0)+1, physical_tick=tick,
                             partner_kind='calibration' if prev is None else 'prior_live',
                             partner_tick=None if prev is None else prev[1], partner_age=age,
                             debt_before=debt, auxiliary_share=share)

    def commit(self, key, sign, tick, read, deficits):
        if sign not in (-1, 1) or type(tick) is not int or tick <= self._last.get(key, -1):
            raise ValueError('Duplicate/nonchronological pair memory receipt')
        if read.ndim != 1 or not bool(torch.isfinite(read).all()) or len(deficits)!=2 or any(
                not math.isfinite(v) or v<0 for v in deficits):
            raise ValueError('Invalid observed read/residual')
        self._reads[(key, sign)] = (read.detach().double().clone(), tick)
        debt = .5*self._debt.get(key, 0.) + .5*min(1., max(deficits))
        self._debt[key] = debt
        self._last[key] = tick
        self._visits[key] = self._visits.get(key, 0)+1
        return debt
