"""Chronological, nested displacement envelopes for owned native training.

The envelope bounds displacement from the same wave origin, not path
length or a spendable additive credit. Unobserved positions cannot update
weights; their declared ordinal only determines a later event's cap.
"""
from __future__ import annotations
import math


def paced_radius(radius, ordinal, total):
    """Linear monotone envelope, with the original ball only at the end."""
    if (type(radius) not in (int,float) or not math.isfinite(radius) or not 0<radius<=4
        or type(ordinal) is not int or type(total) is not int or not 1<=ordinal<=total<=256):
        raise ValueError('Invalid exact supervised budget ordinal')
    return float(radius)*(ordinal/total)


class PacedBudget:
    """Bind the schedule to every declared legal manifest occurrence."""
    def __init__(self, lengths, declared_slots):
        if not lengths or any(type(n) is not int or n<1 for n in lengths) or sum(lengths)>256:
            raise ValueError('Invalid bounded manifest lengths')
        slots=tuple((i,j) for i,n in enumerate(lengths) for j in range(n))
        if set(slots)!=set(declared_slots):
            raise ValueError('Pacing requires complete legal supervised manifest')
        self._ord={slot:i for i,slot in enumerate(slots,1)}
        self.total=len(slots)
        self.last=0

    def observe(self, slot):
        ordinal=self._ord.get(slot, 0)
        if ordinal<=self.last:
            raise ValueError('Unknown, repeated or nonchronological native receipt')
        self.last=ordinal
        return ordinal,self.total
