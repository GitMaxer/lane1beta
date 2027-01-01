"""Detached Zone Activation Pattern (ZAP) planner; no native or memory writes.

The caller supplies observed, source-qualified candidate scores. This module
controls only g. It does not derive evidence, grant HKB read authority, infer
semantic boundaries, or convert an ambiguous HKB result into a fact.
"""
from __future__ import annotations
from dataclasses import dataclass
from hashlib import sha256
from numbers import Integral, Real
import math
import numpy as np

VERSION = "yellow.zap.g.v1"


def _id(x):
    if not isinstance(x, str) or not x or len(x) > 256:
        raise ValueError("explicit bounded identity required")
    return x


def _int(x, low, high):
    if isinstance(x, (bool, np.bool_)) or not isinstance(x, Integral) or not low <= x <= high:
        raise ValueError("bounded integer required")
    return int(x)


def _real(x, low, high):
    if isinstance(x, (bool, np.bool_)) or not isinstance(x, Real) or not math.isfinite(x) or not low <= x <= high:
        raise ValueError("bounded finite real required")
    return float(x)


def _vec(x, n, low, high):
    a = np.asarray(x)
    if a.shape != (n,) or a.dtype.kind not in "fiu" or not np.isfinite(a).all() or np.any(a < low) or np.any(a > high):
        raise ValueError("finite bounded vector required")
    return a.astype(np.float64, copy=True)


def _bytes(h):
    # No dtype coercion or normalization: preserve signed zeros and FP precision.
    a = np.asarray(h)
    if a.shape not in ((64,), (8, 8)) or a.dtype not in (np.dtype('float32'), np.dtype('float64')) or not np.isfinite(a).all():
        raise ValueError("finite HMT-compatible 64D FP32/64 coordinates required")
    return a.dtype.str, a.shape, a.tobytes(order='C')


def fingerprint(h):
    dtype, shape, raw = _bytes(h)
    return sha256(repr((dtype,shape)).encode('ascii') + raw).hexdigest()


@dataclass(frozen=True)
class Topology:
    """Explicit 2..8 zones; edges are undirected, canonical, admissible only."""
    identity: str
    zone_cost: tuple[int, ...]
    edge_cost: tuple[tuple[int,int,int], ...]

    def __post_init__(self):
        _id(self.identity)
        n = len(self.zone_cost)
        _int(n,2,8)
        object.__setattr__(self,'zone_cost',tuple(_int(c,1,1_000_000) for c in self.zone_cost))
        edges = tuple(sorted((_int(a,0,n-1),_int(b,0,n-1),_int(c,1,1_000_000)) for a,b,c in self.edge_cost))
        if any(a>=b for a,b,c in edges) or len({(a,b) for a,b,c in edges})!=len(edges):
            raise ValueError("canonical unique edges required")
        object.__setattr__(self, 'edge_cost', edges)

    @property
    def edges(self):
        return tuple((a,b) for a,b,c in self.edge_cost)

    @property
    def full_cost(self):
        return sum(self.zone_cost)+sum(c for a,b,c in self.edge_cost)


@dataclass(frozen=True)
class Hypothesis:
    identity: str
    zones: tuple[int,...]
    edges: tuple[tuple[int,int],...] = ()

    def __post_init__(self):
        _id(self.identity)
        zones = tuple(sorted(_int(z,0,7) for z in self.zones))
        edges = tuple(sorted((_int(a,0,7),_int(b,0,7)) for a,b in self.edges))
        if not zones or len(set(zones))!=len(zones) or len(set(edges))!=len(edges) or any(a>=b or a not in zones or b not in zones for a,b in edges):
            raise ValueError("nonempty unique zones, unique endpoint-contained edges required")
        object.__setattr__(self,'zones',zones)
        object.__setattr__(self,'edges',edges)


@dataclass(frozen=True)
class Evidence:
    """Immutable external scores and routing qualifiers, no target IDs.

    All scores are caller-provided bounded utilities, not confirmed knowledge.
    Only an explicitly verified unique upstream status admits controller choice.
    Source/geometry/context/generation are asserted joins: callers must validate
    their actual current receipt against the owner. This is not a trusted signer.
    """
    source: str
    context: str
    geometry: str
    h_sha: str
    generation: int
    zone: tuple[float,...]
    edge: tuple[float,...]
    status: str = 'unknown'

    def __post_init__(self):
        for x in (self.source,self.context,self.geometry,self.h_sha): _id(x)
        if len(self.h_sha)!=64 or any(c not in '0123456789abcdef' for c in self.h_sha): raise ValueError('digest required')
        _int(self.generation,0,2**53-1)
        if self.status not in ('unique','qualified','unknown','ambiguous','stale','deferred'): raise ValueError('explicit status required')
        object.__setattr__(self,'zone',tuple(self.zone)); object.__setattr__(self,'edge',tuple(self.edge))


@dataclass(frozen=True)
class Chemistry:
    atp_reserve: float
    ado_burden: float
    # Relative policy, NOT joules. Parity with HKB-06 width ceilings.
    def __post_init__(self):
        _real(self.atp_reserve,0,1); _real(self.ado_burden,0,1)
    def ceiling(self):
        if self.atp_reserve<.25 or self.ado_burden>.75: return 0
        if self.atp_reserve<.65 or self.ado_burden>.35: return 256
        return 512


@dataclass(frozen=True)
class CalibrationRow:
    source: str
    context: str
    logits: tuple[float,...]
    correct: int


@dataclass(frozen=True)
class Temperature:
    context: str
    value: float
    calibration_sources: tuple[str,...]
    nll: float

    def __post_init__(self):
        object.__setattr__(self,'calibration_sources',tuple(self.calibration_sources))
        _id(self.context); _real(self.value,.125,8.)
        if len(self.calibration_sources)<8 or len(set(self.calibration_sources))!=len(self.calibration_sources): raise ValueError('at least 8 independent CAL sources')
        for s in self.calibration_sources: _id(s)
        _real(self.nll,0.,1.e4)


def _logsoftmax(x, temperature):
    a=np.asarray(x,dtype=float)/temperature
    a-=a.max()
    return a-np.log(np.exp(a).sum())


def fit_temperature(rows, context, *, fit_sources=()):
    """CAL-only finite grid, tie -> closer to identity (T=1)."""
    rows=tuple(rows); _id(context)
    if not 8 <= len(rows) <= 8192: raise ValueError('bounded independent CAL cohort required')
    sources=tuple(_id(row.source) for row in rows)
    if len(set(sources))!=len(sources) or set(sources)&set(fit_sources): raise ValueError('CAL leakage or duplicate')
    checked=[]
    for r in rows:
        if type(r) is not CalibrationRow or r.context!=context: raise ValueError('CAL context mismatch')
        n=_int(len(r.logits),2,64)
        checked.append((_vec(r.logits,n,-1.e3,1.e3),_int(r.correct,0,n-1)))
    def loss(t): return float(np.mean([-_logsoftmax(x,t)[i] for x,i in checked]))
    # Explicit bounded grid, no held tuning, no claim of continuous optimum.
    candidates=np.exp2(np.linspace(-3,3,121)); value=min(candidates,key=lambda t:(loss(t),abs(math.log(t)),t))
    return Temperature(context,float(value),sources,loss(value))


@dataclass(frozen=True)
class Alternative:
    identity: str
    cost: int
    score: float
    probability: float
    zones: tuple[int,...]
    edges: tuple[tuple[int,int],...]
    zone_weight: tuple[float,...]
    edge_weight: tuple[float,...]


@dataclass(frozen=True)
class Decision:
    status: str
    reason: str
    knowledge_sha: str
    budget: int
    temperature: float
    alternatives: tuple[Alternative,...]
    chosen: Alternative | None


def route(h, topology, hypotheses, evidence, chemistry, calibration, *, expected_source, expected_context, expected_generation, budget, min_probability=.55, min_margin=.10, min_score=0., cost_penalty=.25):
    """Rank explicit feasible hypotheses without executing operators or altering h.

    Incomplete evidence returns no candidate; calibrated softmax probabilities
    are conditional on *submitted feasible hypothesis set*, not global confidence.
    A caller may use `alternatives` for further qualified sensing, never as facts.
    """
    before=_bytes(h); digest=fingerprint(h)
    if not all(type(a) is b for a,b in ((topology,Topology),(evidence,Evidence),(chemistry,Chemistry),(calibration,Temperature))): raise ValueError('explicit typed inputs required')
    _id(expected_source); _id(expected_context); _int(expected_generation,0,2**53-1)
    budget=_int(budget,0,topology.full_cost)
    min_probability=_real(min_probability,0,1); min_margin=_real(min_margin,0,1); min_score=_real(min_score,-1.e3,1.e3); cost_penalty=_real(cost_penalty,0,1.e3)
    effective_budget=min(budget,topology.full_cost*chemistry.ceiling()//512)
    factor=float(np.clip(chemistry.atp_reserve/(1+chemistry.ado_burden),.30,1.30))
    t=calibration.value*factor
    def out(status,reason,alts=(),chosen=None):
        if _bytes(h)!=before: raise RuntimeError('h changed during ZAP planning')
        return Decision(status,reason,digest,effective_budget,t,alts,chosen)
    # Only explicit upstream uniqueness can support one controller choice.
    # General qualified/routed status is NOT uniqueness; no default grant.
    if evidence.status!='unique': return out('abstain','upstream_'+evidence.status)
    if (evidence.source!=expected_source or evidence.context!=expected_context or evidence.geometry!=topology.identity or evidence.generation!=expected_generation or evidence.h_sha!=digest): return out('abstain','receipt_mismatch')
    if calibration.context!=expected_context or evidence.source in calibration.calibration_sources: return out('abstain','calibration_context_or_source_reuse')
    if effective_budget==0: return out('deferred','metabolic_or_requested_budget')
    n,m=len(topology.zone_cost),len(topology.edges)
    z=_vec(evidence.zone,n,-1.e3,1.e3); e=_vec(evidence.edge,m,-1.e3,1.e3)
    hypotheses=tuple(hypotheses)
    if not 2<=len(hypotheses)<=64 or any(type(p) is not Hypothesis for p in hypotheses) or len({p.identity for p in hypotheses})!=len(hypotheses) or len({(p.zones,p.edges) for p in hypotheses})!=len(hypotheses): raise ValueError('2..64 distinct hypotheses required')
    edge_idx={edge:i for i,edge in enumerate(topology.edges)}
    edge_cost={(a,b):c for a,b,c in topology.edge_cost}
    # Chemistry modifies relative cost and temperature, not knowledge or measured efficacy.
    # At ATP=1/ADO=0, factor=1 and penalty=cost_penalty (neutral parity).
    penalty=cost_penalty/factor
    scored=[]
    for p in hypotheses:
        if any(i>=n for i in p.zones) or any(ab not in edge_idx for ab in p.edges): raise ValueError('hypothesis outside admitted topology')
        zi=list(p.zones); ei=[edge_idx[ab] for ab in p.edges]
        cost=sum(topology.zone_cost[i] for i in zi)+sum(edge_cost[ab] for ab in p.edges)
        if cost>effective_budget: continue
        # Mean prevents automatic preference for larger routes; cost separate.
        local=np.concatenate((z[zi],e[ei])); score=float(local.mean()-penalty*cost/topology.full_cost)
        weights=np.exp(_logsoftmax(local,t)); zw=np.zeros(n); ew=np.zeros(m)
        zw[zi]=weights[:len(zi)]; ew[ei]=weights[len(zi):]
        scored.append((p.identity,cost,score,p.zones,p.edges,tuple(map(float,zw)),tuple(map(float,ew))))
    if len(scored)<2: return out('deferred','insufficient_feasible_alternatives')
    # Fix arithmetic order as well as output order (bitwise caller permutation parity).
    scored.sort(key=lambda row:row[0])
    probs=np.exp(_logsoftmax([row[2] for row in scored],t))
    alts=tuple(sorted((Alternative(i,c,s,float(p),zones,edges,zw,ew) for (i,c,s,zones,edges,zw,ew),p in zip(scored,probs)),key=lambda a:(-a.score,a.identity)))
    top,second=alts[:2]
    # Exact ties never authorize a choice, even with zero configured margins.
    if top.score<=second.score or top.probability<min_probability or top.probability-second.probability<min_margin or top.score<min_score:
        return out('abstain','insufficient_discrimination',alts)
    return out('selected','controller_only',alts,top)
