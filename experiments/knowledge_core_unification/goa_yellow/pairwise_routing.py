"""Small read-only contextual pairwise switch table for GOA.

The table contains group-balanced verified semantic regret and charged-cost
regret aggregates, never HKB facts, entities, vectors, or answers. Runtime
uses at most three precharged key lookups; no scan of FIT examples. A static
fallback remains the default. Group-neighborhood safety is empirical, not a
population guarantee. The independent CAL/GATE protocols are external.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from types import MappingProxyType
from math import isfinite
from typing import Iterable


@dataclass(frozen=True)
class ContextKey:
    law_count: int
    guard_count: int
    max_depth: int
    shared_prefix: bool
    role_count: int
    pinned_count: int
    direct_rows: int
    direct_work: int
    remaining: int
    direct_verified: bool

    def __post_init__(self):
        for name in ("law_count","guard_count","max_depth","role_count","pinned_count","direct_rows","direct_work","remaining"):
            if type(getattr(self,name)) is not int or getattr(self,name)<0:
                raise ValueError(f"{name} must be a nonnegative integer")
        if type(self.shared_prefix) is not bool or type(self.direct_verified) is not bool:
            raise ValueError("boolean context flags required")

    def keys(self):
        # Three predeclared hierarchical levels. No task/owner IDs or
        # knowledge labels appear in a lookup key.
        cap=0 if self.remaining<128 else 1 if self.remaining<384 else 2 if self.remaining<896 else 3
        depth=min(self.max_depth,4)
        law=0 if not self.law_count else 1 if self.law_count==1 else 2
        guard=0 if not self.guard_count else 1 if self.guard_count==1 else 2
        rows=0 if not self.direct_rows else 1 if self.direct_rows==1 else 2
        roles=0 if self.role_count<=4 else 1 if self.role_count<=8 else 2
        work=0 if self.direct_work<=20 else 1 if self.direct_work<=50 else 2
        return (
            (2,law,guard,depth,int(self.shared_prefix),roles,int(bool(self.pinned_count)),rows,work,cap,int(self.direct_verified)),
            (1,law,int(bool(guard)),depth,int(self.shared_prefix),cap),
            (0,int(bool(guard)),depth,cap),
        )


@dataclass(frozen=True)
class PairFeedback:
    group: str
    context: ContextKey
    alternative: str
    quality_delta: float
    utility_delta: float

    def __post_init__(self):
        if not isinstance(self.group,str) or not self.group or not isinstance(self.alternative,str) or not self.alternative:
            raise ValueError("group and alternative required")
        if not isinstance(self.context, ContextKey):
            raise ValueError("typed context required")
        if not isfinite(self.quality_delta) or not -1<=self.quality_delta<=1:
            raise ValueError("quality delta out of range")
        if not isfinite(self.utility_delta) or not -1.1<=self.utility_delta<=1.1:
            raise ValueError("utility delta out of range")


@dataclass(frozen=True)
class Regret:
    alternative: str
    mean_quality: float
    min_group_quality: float
    mean_utility: float
    min_group_utility: float
    regressions: int
    rows: int
    groups: int


@dataclass(frozen=True)
class SwitchDecision:
    policy: str
    reason: str
    lookups: int


@dataclass(frozen=True)
class Bucket:
    key: tuple[int,...]
    mean: tuple[Regret,...]
    safe: tuple[Regret,...]


@dataclass(frozen=True)
class SwitchTable:
    anchor: str
    buckets: tuple[Bucket,...]
    min_gain: float=.005
    supported_pairs: int = 0
    mean_pairs: int = 0
    safe_pairs: int = 0
    _lookup: object = field(init=False, repr=False, compare=False)

    def __post_init__(self):
        # Construct immutable lookup once, outside query execution.
        table={b.key:b for b in self.buckets}
        if len(table)!=len(self.buckets):
            raise ValueError("duplicate bucket")
        object.__setattr__(self,"_lookup",MappingProxyType(table))

    def has_switches(self, robust: bool) -> bool:
        """Offline activation check; an empty table requires no query fee."""
        return any(b.safe if robust else b.mean for b in self.buckets)

    def filtered_safe(self, allowed: frozenset[str]):
        """Compile CAL-approved actions offline; runtime only one candidate read."""
        buckets=tuple(Bucket(b.key,b.mean,tuple(e for e in b.safe if e.alternative in allowed))
                      for b in self.buckets)
        return SwitchTable(self.anchor,buckets,self.min_gain,self.supported_pairs,
                           self.mean_pairs,sum(len(b.safe) for b in buckets))

    @classmethod
    def fit(cls, anchor: str, rows: Iterable[PairFeedback], *, min_rows=8,min_groups=3,min_gain=.005):
        if not isinstance(anchor,str) or not anchor or type(min_rows) is not int or type(min_groups) is not int or min_rows<2 or min_groups<2 or not isfinite(min_gain) or min_gain<0:
            raise ValueError("invalid switch-table configuration")
        groups={}
        for r in rows:
            if r.alternative==anchor:
                continue
            for key in r.context.keys():
                groups.setdefault(key,{}).setdefault(r.alternative,{}).setdefault(r.group,[]).append(r)
        buckets=[]
        supported=mean_pairs=safe_pairs=0
        for key,alternatives in groups.items():
            estimated=[]
            for alt, by_group in alternatives.items():
                n=sum(len(v) for v in by_group.values())
                if n<min_rows or len(by_group)<min_groups:
                    continue
                supported+=1
                q=[sum(r.quality_delta for r in rows)/len(rows) for rows in by_group.values()]
                u=[sum(r.utility_delta for r in rows)/len(rows) for rows in by_group.values()]
                regressions=sum(r.quality_delta<0 for rows in by_group.values() for r in rows)
                estimated.append(Regret(alt,sum(q)/len(q),min(q),sum(u)/len(u),min(u),regressions,n,len(q)))
            mean=tuple(sorted((e for e in estimated if e.mean_quality>=0 and e.mean_utility>=min_gain),
                              key=lambda e:(-e.mean_utility,e.alternative)))
            safe=tuple(sorted((e for e in estimated if e.regressions==0 and e.min_group_quality>=0 and e.min_group_utility>=min_gain),
                              key=lambda e:(-e.min_group_utility,-e.mean_utility,e.alternative)))
            mean_pairs+=len(mean)
            safe_pairs+=len(safe)
            if mean or safe:
                buckets.append(Bucket(key,mean,safe))
        return cls(anchor,tuple(sorted(buckets,key=lambda b:b.key)),min_gain,supported,mean_pairs,safe_pairs)

    def choose(self, context: ContextKey, *, robust: bool, allowed: frozenset[str]|None=None) -> SwitchDecision:
        if type(robust) is not bool:
            raise ValueError("robust must be boolean")
        table=self._lookup
        for n,key in enumerate(context.keys(),1):
            bucket=table.get(key)
            if bucket:
                candidates=bucket.safe if robust else bucket.mean
                if candidates and allowed is None:
                    return SwitchDecision(candidates[0].alternative,"safe_pairwise_switch" if robust else "mean_pairwise_switch",n)
                for candidate in candidates:
                    if candidate.alternative in allowed:
                        return SwitchDecision(candidate.alternative,"safe_pairwise_switch" if robust else "mean_pairwise_switch",n)
        return SwitchDecision(self.anchor,"static_anchor",3)


def calibrate_safe_switches(table: SwitchTable, rows: Iterable[PairFeedback], *, min_switches=4,min_groups=2) -> frozenset[str]:
    """Permit only alternatives whose proposed safe CAL switches do not regress.

    Inputs include independent CAL pair rows scored under charged router
    execution budgets. FIT rows must not be supplied here by caller.
    """
    if type(min_switches) is not int or type(min_groups) is not int or min_switches<1 or min_groups<1:
        raise ValueError("invalid CAL support")
    proposed={}
    for r in rows:
        pick=table.choose(r.context,robust=True)
        if pick.policy==r.alternative and pick.policy!=table.anchor:
            proposed.setdefault(pick.policy,[]).append(r)
    allowed=[]
    for policy,rs in proposed.items():
        if len(rs)>=min_switches and len({r.group for r in rs})>=min_groups and all(r.quality_delta>=0 for r in rs) and sum(r.utility_delta for r in rs)>0:
            allowed.append(policy)
    return frozenset(allowed)
