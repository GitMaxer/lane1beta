"""RFC-05: bounded receding-horizon planning over RFC-04 geometric hypotheses.

All availability feedback is external. A candidate route is not an observed
transition, an execution permission, a causal claim, or proof of reachability.
The stationary world/epoch, finite anchor set, action labels, and metric frame
are caller supplied. Search never invokes an environment callback.
"""
from collections import defaultdict, OrderedDict
from dataclasses import dataclass, field, replace
from hashlib import sha256
from heapq import heappop, heappush
from itertools import count
from types import MappingProxyType
import math
import numpy as np

from connectome import RelationalFiberConnectome
from emergent_roles import _frozen
from noncommutative_geometry import MetricFrame, TransportBank, compile_path


def _hash(*x):
    return sha256(repr(x).encode()).hexdigest()


def _id(x):
    return isinstance(x, str) and bool(x)


def _nonnegative(x):
    return isinstance(x, (int, float, np.number)) and np.isfinite(x) and x >= 0


def _int(x, minimum=0):
    return type(x) is int and x >= minimum


@dataclass(frozen=True)
class Proposal:
    source: str
    relation: str
    target: str | None
    distance: float
    gap: float
    error_radius: float


@dataclass(frozen=True)
class GeometricCatalog:
    """Immutable one-step candidate cache, independent of world availability.

    Unlike repeated snapping during RFC-04 rollout, the cache is only a
    discrete proposal index. Continuous path integration is reported separately.
    The frame is fixed within this planning epoch; rebind on a context switch.
    """
    world: str
    epoch: str
    scope: str
    bank: TransportBank
    frame: MetricFrame
    ids: tuple[str, ...]
    anchors: np.ndarray
    costs: object
    proposals: object
    positions: object
    anchor_digest: str
    build_macs: int
    pair_scans: int
    slack: float

    @classmethod
    def build(cls, index: RelationalFiberConnectome, bank: TransportBank,
              frame: MetricFrame, *, world, epoch, costs=None, slack=.005,
              max_nodes=4096, max_pairs=2_000_000, max_macs=100_000_000):
        if not (_id(world) and _id(epoch) and _nonnegative(slack)
                and _int(max_nodes, 1) and _int(max_pairs) and _int(max_macs)):
            raise ValueError("invalid catalog scope or budget")
        if (index.dim, frame.dim, frame.space) != (bank.dim, bank.dim, bank.space):
            raise ValueError("incompatible coordinate lineage")
        ids = tuple(index.ids)
        n, d = len(ids), bank.dim
        costs = dict((r, 1.) for r in bank.relations) if costs is None else dict(costs)
        if not costs or any(bank.model(r) is None or not _nonnegative(c) or c <= 0
                            for r, c in costs.items()):
            raise ValueError("supported actions and strictly positive energy costs required")
        costs = dict(sorted((r, float(c)) for r, c in costs.items()))
        # Coordinate application MACs + N^2 dot-product distance arithmetic.
        # Pairwise distance comparisons and scalar/sorting work are separate.
        pairs = n*n*len(costs)
        macs = n*frame.macs + sum(n*bank.model(r).operator.macs for r in costs) + pairs*d
        if n > max_nodes or pairs > max_pairs or macs > max_macs:
            raise ValueError("catalog compute budget")
        a = _frozen(frame.canonical(np.asarray([index.anchor(i) for i in ids], dtype=float)))
        norms = np.sum(a*a, axis=1)
        proposals = {}
        for r in costs:
            model = bank.model(r)
            predicted = model.operator.apply(a)
            # One row at a time: no N×N distance matrix retained.
            for i, x in enumerate(predicted):
                ds = np.sqrt(np.maximum(0., norms + x@x - 2*(a@x)))
                j = int(np.argmin(ds))
                dist = float(ds[j])
                gap = float(np.partition(ds, 1)[1]-dist) if n > 1 else 0.
                radius = model.error_radius + slack
                dest = ids[j] if n > 1 and dist <= radius and gap > 2*radius else None
                proposals[ids[i], r] = Proposal(ids[i], r, dest, dist, gap, model.error_radius)
        digest = index.anchor_digest()
        scope = _hash("RFC05", world, epoch, bank.snapshot, frame.fingerprint,
                      ids, digest, tuple(costs.items()), float(slack))
        return cls(world, epoch, scope, bank, frame, ids, a, MappingProxyType(costs),
                   MappingProxyType(proposals), MappingProxyType({i:j for j,i in enumerate(ids)}),
                   digest, macs, pairs, float(slack))

    def anchor(self, node):
        return self.anchors[self.positions[node]]

    def measure(self, node, local, uncertainty):
        """Check declared observation against known anchor in pinned frame."""
        if node not in self.positions or not _nonnegative(uncertainty):
            raise ValueError("unknown observed anchor or invalid uncertainty")
        x = self.frame.canonical(local)
        if x.shape != (self.bank.dim,) or np.linalg.norm(x-self.anchor(node)) > uncertainty+self.slack:
            raise ValueError("observation inconsistent with declared anchor")
        return _frozen(x)


@dataclass(frozen=True)
class EdgeReceipt:
    scope: str
    event_id: str
    observer: str
    source: str
    relation: str
    destination: str
    outcome: str  # traversed | available (inspection only) | blocked
    request_id: str | None = None
    kind: str = "traversal"  # traversal | independent_inspection


@dataclass(frozen=True)
class EdgeEvidence:
    source: str
    relation: str
    destination: str | None
    status: str  # observed | blocked | conflict
    event_ids: tuple[str, ...]


class EvidenceLedger:
    """Append-only external receipts, with sticky conflict and bounded memory.

    IDs are provenance bookkeeping, NOT authentication or statistical proof of
    independence. No model output is eligible for insertion by the planner.
    Offline observations are accepted only through this explicit trusted-input API.
    """
    def __init__(self, catalog, *, max_receipts=8192, prior_ids=()):
        if not _int(max_receipts, 1):
            raise ValueError("positive receipt budget required")
        prior = frozenset(prior_ids)
        if len(prior)>max_receipts or any(not _id(i) for i in prior):
            raise ValueError("invalid prior receipt IDs")
        self.catalog = catalog
        self.max_receipts = max_receipts
        self._events = set(prior)
        self._requests = set()
        self._edges = {}
        self._receipts = []
        self._version = 0

    @property
    def version(self):
        return self._version

    @property
    def receipts(self):
        return tuple(self._receipts)

    @property
    def used_events(self):
        return frozenset(self._events)

    @property
    def remaining(self):
        return self.max_receipts-len(self._events)

    def edge(self, source, relation):
        return self._edges.get((source, relation))

    def edges(self):
        return tuple(self._edges[k] for k in sorted(self._edges))

    def _fresh(self, event_id):
        if (not _id(event_id) or event_id in self._events
                or event_id in self.catalog.bank.seen_events or self.remaining<=0):
            raise ValueError("receipt replay, fitting event, or exhausted receipt budget")

    def start(self, event_id):
        self._fresh(event_id)
        self._events.add(event_id)

    def record(self, receipt: EdgeReceipt):
        if not isinstance(receipt, EdgeReceipt):
            raise ValueError("external edge receipt required")
        c = self.catalog
        if (receipt.scope != c.scope or not _id(receipt.observer)
                or receipt.source not in c.positions or receipt.destination not in c.positions
                or receipt.relation not in c.costs
                or receipt.kind not in ("traversal","independent_inspection")
                or receipt.outcome not in (("traversed","blocked") if receipt.kind=="traversal" else ("available","blocked"))
                or (receipt.outcome == "blocked" and receipt.destination != receipt.source)
                or (receipt.request_id is not None and not _id(receipt.request_id))):
            raise ValueError("invalid or out-of-scope edge evidence")
        self._fresh(receipt.event_id)
        if receipt.request_id is not None and receipt.request_id in self._requests:
            raise ValueError("request replay")
        key = receipt.source, receipt.relation
        prev = self._edges.get(key)
        status = "blocked" if receipt.outcome == "blocked" else "observed"
        dest = receipt.destination if status == "observed" else None
        if prev is not None and (prev.status, prev.destination) != (status, dest):
            status, dest = "conflict", None
        ids = (prev.event_ids if prev is not None else ())+(receipt.event_id,)
        edge = EdgeEvidence(*key, dest, status, ids)
        self._events.add(receipt.event_id)
        if receipt.request_id is not None:self._requests.add(receipt.request_id)
        self._receipts.append(receipt)
        self._edges[key] = edge
        self._version += 1
        return edge

    def rebind(self, catalog):
        """Explicit new epoch/context; old edges invalid, old IDs stay spent."""
        if catalog.scope == self.catalog.scope:
            raise ValueError("new planning scope required")
        new=EvidenceLedger(catalog, max_receipts=self.max_receipts, prior_ids=self._events)
        new._requests=set(self._requests)
        return new


@dataclass(frozen=True)
class SearchBudget:
    max_steps: int = 16
    max_unknown: int = 16
    max_expansions: int = 512
    max_generated: int = 2048
    max_potential_scans: int = 8192
    max_integration_macs: int = 100_000
    max_energy: float = 32.

    def __post_init__(self):
        if (not all(_int(x) for x in (self.max_steps,self.max_unknown,self.max_expansions,
                                      self.max_generated,self.max_potential_scans,self.max_integration_macs))
                or not _nonnegative(self.max_energy)):
            raise ValueError("invalid bounded search parameters")


@dataclass(frozen=True)
class PlanEdge:
    source: str
    relation: str
    destination: str
    evidence: str  # observed | geometric_candidate
    event_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class IntegratedPath:
    prefix: int
    endpoint_error: float
    radius: float
    macs: int
    status: str  # consistent | uncertain | inconsistent | budget


@dataclass(frozen=True)
class PathHypothesis:
    edges: tuple[PlanEdge, ...]
    cost: float  # energy + unknown penalty
    energy: float
    unknown: int
    integration: IntegratedPath
    status: str  # evidence_path | geometric_candidate
    scope: str
    ledger_version: int

    @property
    def relations(self):
        return tuple(e.relation for e in self.edges)


@dataclass(frozen=True)
class SearchResult:
    status: str
    hypotheses: tuple[PathHypothesis, ...]
    expansions: int
    generated: int
    potential_scans: int
    potential_cache_hit: bool
    integration_macs: int
    bounded: bool
    frontier_peak: int


@dataclass(frozen=True)
class _Label:
    node: str
    edges: tuple[PlanEdge, ...]
    energy: float
    unknown: int
    cost: float
    first: str


def integrate_path(catalog, state, start_radius, edges, max_macs):
    """Continuous state rollout, NOT the discrete cache's per-edge anchor reset.

    Starts at the actual measured canonical activity, propagates uncertainty;
    no imagined intermediate state is treated as an independent observation.
    """
    x = np.asarray(state, dtype=float)
    if x.shape != (catalog.bank.dim,) or not np.isfinite(x).all() or not _nonnegative(start_radius):
        raise ValueError("invalid canonical planning state")
    radius = float(start_radius)
    macs = prefix = 0
    error = 0.
    status = "consistent"
    for i, e in enumerate(edges):
        model = catalog.bank.model(e.relation)
        work=model.operator.macs+len(catalog.ids)*catalog.bank.dim
        if macs+work > max_macs:
            return IntegratedPath(prefix, error, radius, macs, "budget")
        x = model.operator.apply(x)
        macs += work
        radius = model.operator.lipschitz*radius+model.error_radius
        distances = np.linalg.norm(catalog.anchors-x, axis=1)
        j = catalog.positions[e.destination]
        error = float(distances[j])
        other = min((v for k,v in enumerate(distances) if k!=j), default=0.)
        bound = radius+catalog.slack
        if error > bound or error >= other:
            status = "inconsistent"
        elif other-error <= 2*bound and status != "inconsistent":
            status = "uncertain"
        elif status == "consistent":
            prefix = i+1
    return IntegratedPath(prefix, error, radius, macs, status)


class GeometricPlanner:
    """Bounded best-first search, distinct-first-action hypotheses.

    A relaxed reverse shortest-energy potential uses cached geometric edges
    plus observed redirects; ignores blockage/conflict/uncertainty cost, so is
    admissible for the current *proposal graph*, not the unknown real graph.
    A cache entry is invalidated when an observed transition adds a new arc.
    """
    def __init__(self, catalog, *, cache_entries=8):
        if not _int(cache_entries):
            raise ValueError("invalid potential cache size")
        self.catalog = catalog
        self.cache_entries = cache_entries
        self._potential_cache = OrderedDict()

    def _check(self, ledger):
        if ledger.catalog.scope != self.catalog.scope:
            raise ValueError("stale planning scope")

    def _edges(self, ledger, source, allow_unknown):
        for r in self.catalog.costs:
            e = ledger.edge(source, r)
            if e is not None:
                if e.status == "observed":
                    yield PlanEdge(source,r,e.destination,"observed",e.event_ids)
                continue
            p = self.catalog.proposals[source,r]
            if allow_unknown and p.target is not None:
                yield PlanEdge(source,r,p.target,"geometric_candidate")

    def _potential(self, ledger, goal, budget, use_potential):
        if not use_potential:
            return {}, 0, False
        c = self.catalog
        redirects = tuple((e.source,e.relation,e.destination) for e in ledger.edges()
                          if e.status=="observed" and c.proposals[e.source,e.relation].target!=e.destination)
        key = goal, redirects
        if key in self._potential_cache:
            self._potential_cache.move_to_end(key)
            return self._potential_cache[key], 0, True
        arcs = [(p.source,p.relation,p.target) for p in c.proposals.values() if p.target is not None]
        arcs.extend(redirects)
        # Work quota accounts for both construction and reverse relaxation scans.
        if len(arcs)*2 > budget:
            return {}, 0, False
        reverse = defaultdict(list)
        for a,r,b in arcs:
            reverse[b].append((a,c.costs[r]))
        scans = len(arcs)
        dist = {goal:0.}
        heap = [(0.,goal)]
        while heap:
            d,node = heappop(heap)
            if d != dist[node]:
                continue
            for src,cost in reverse[node]:
                scans+=1
                if d+cost < dist.get(src,math.inf):
                    dist[src]=d+cost
                    heappush(heap,(d+cost,src))
        # Unreachable in relaxation is not an observed impossibility. Use zero
        # heuristic for such nodes, and allow finite bounded exploration.
        if self.cache_entries:
            self._potential_cache[key]=dist
            while len(self._potential_cache)>self.cache_entries:
                self._potential_cache.popitem(last=False)
        return dist, scans, False

    def search(self, ledger, start, goal, *, state=None, start_radius=0.,
               budget=SearchBudget(), unknown_penalty=.75, alternatives=2,
               allow_unknown=True, use_potential=True):
        self._check(ledger)
        c=self.catalog
        if (start not in c.positions or goal not in c.positions or not _nonnegative(unknown_penalty)
                or not _int(alternatives,1) or not _nonnegative(start_radius)):
            raise ValueError("unknown endpoint or invalid search parameters")
        state = c.anchor(start) if state is None else np.asarray(state,dtype=float)
        if (state.shape!=(c.bank.dim,) or not np.isfinite(state).all()
                or np.linalg.norm(state-c.anchor(start))>start_radius+c.slack):
            raise ValueError("initial observation inconsistent with source")
        if start==goal:
            return SearchResult("already_at_goal",(),0,0,0,False,0,False,0)
        if not budget.max_expansions or not budget.max_generated or not budget.max_steps:
            return SearchResult("budget_exhausted",(),0,0,0,False,0,True,0)
        h,scans,cache_hit=self._potential(ledger,goal,budget.max_potential_scans,use_potential)
        # Retain Pareto labels by node and first action. For one requested
        # hypothesis the first action needn't be part of the dominance key.
        labels=defaultdict(list)
        root=_Label(start,(),0.,0,0.,"")
        serial=count()
        heap=[]
        def key(s):return (s.node,s.first if alternatives>1 else "")
        def dominates(a,b):
            return len(a.edges)<=len(b.edges) and a.unknown<=b.unknown and a.energy<=b.energy+1e-12
        def push(s):
            bucket=labels[key(s)]
            if any(dominates(a,s) for a in bucket):return False
            labels[key(s)]=[a for a in bucket if not dominates(s,a)]+[s]
            heappush(heap,(s.cost+h.get(s.node,0.),s.cost,len(s.edges),next(serial),s))
            return True
        push(root)
        expansions=0;generated=1;peak=1;bounded=False
        found=[];firsts=set()
        while heap:
            _,_,_,_,s=heappop(heap)
            if not any(a is s for a in labels[key(s)]):continue
            if s.node==goal:
                if s.first not in firsts:
                    found.append(s);firsts.add(s.first)
                if len(found)>=alternatives:break
                continue
            if s.first in firsts or len(s.edges)>=budget.max_steps:continue
            if expansions>=budget.max_expansions:
                bounded=True;break
            expansions+=1
            for e in self._edges(ledger,s.node,allow_unknown):
                if generated>=budget.max_generated:
                    bounded=True;break
                # A generated arc consumes budget even if its label is dominated.
                generated+=1
                energy=s.energy+c.costs[e.relation]
                unknown=s.unknown+int(e.evidence!="observed")
                if energy>budget.max_energy or unknown>budget.max_unknown:continue
                n=_Label(e.destination,s.edges+(e,),energy,unknown,
                         energy+unknown_penalty*unknown,s.first or e.relation)
                push(n)
                peak=max(peak,len(heap))
            if bounded:break
        out=[];spent=0
        for s in sorted(found,key=lambda z:(z.cost,len(z.edges),tuple(e.relation for e in z.edges))):
            integration=integrate_path(c,state,start_radius,s.edges,max(0,budget.max_integration_macs-spent))
            spent+=integration.macs
            out.append(PathHypothesis(s.edges,s.cost,s.energy,s.unknown,integration,
                                      "evidence_path" if s.unknown==0 else "geometric_candidate",
                                      c.scope,ledger.version))
        status="plan" if out else ("budget_exhausted" if bounded else "no_candidate")
        return SearchResult(status,tuple(out),expansions,generated,scans,cache_hit,spent,bounded,peak)

    def frontier(self, ledger, start, goal, *, budget=SearchBudget(), geometric=True):
        """Reach an unobserved action through observed-only prefixes.

        Returns a probe request candidate even if no operator endpoint is
        identifiable; never fabricates a destination. Uniform observed-only
        frontier exploration is available as a comparator (geometric=False).
        """
        self._check(ledger)
        c=self.catalog
        if start not in c.positions or goal not in c.positions:raise ValueError("unknown frontier node")
        if not budget.max_expansions or not budget.max_generated or not budget.max_steps:
            return None,0,0
        serial=count();heap=[(0.,0,next(serial),start,())]
        dist=defaultdict(list);dist[start]=[(0,0.)];expanded=0;generated=1
        best=None
        while heap and expanded<budget.max_expansions and generated<budget.max_generated:
            energy,depth,_,node,path=heappop(heap)
            if (depth,energy) not in dist[node] or depth>=budget.max_steps:continue
            expanded+=1
            for r,cost in c.costs.items():
                if generated>=budget.max_generated:break
                generated+=1
                if energy+cost>budget.max_energy:continue
                e=ledger.edge(node,r)
                if e is None:
                    p=c.proposals[node,r]
                    d=float(np.linalg.norm(c.anchor(p.target or node)-c.anchor(goal))) if geometric else 0.
                    score=(energy+cost+d,depth,node,r)
                    if best is None or score<best[0]:
                        best=(score,path,node,r,p.target)
                elif e.status=="observed" and depth+1<budget.max_steps:
                    ne=energy+cost; nd=depth+1; bucket=dist[e.destination]
                    if not any(d<=nd and ec<=ne+1e-12 for d,ec in bucket):
                        dist[e.destination]=[(d,ec) for d,ec in bucket if not(nd<=d and ne<=ec+1e-12)]+[(nd,ne)]
                        pe=PlanEdge(node,r,e.destination,"observed",e.event_ids)
                        heappush(heap,(ne,depth+1,next(serial),e.destination,path+(pe,)))
        return (None if best is None else best[1:]),expanded,generated


@dataclass(frozen=True)
class StateObservation:
    scope: str
    event_id: str
    observer: str
    node: str
    local_state: np.ndarray
    uncertainty: float = 0.


@dataclass(frozen=True)
class ActionRequest:
    request_id: str
    scope: str
    source: str
    relation: str
    expected: str | None
    kind: str  # observed_step | probe
    ledger_version: int


@dataclass(frozen=True)
class Decision:
    status: str
    request: ActionRequest | None
    plan: SearchResult | None


@dataclass(frozen=True)
class Feedback:
    request_id: str
    relation: str
    source: str
    outcome: str
    observation: StateObservation


@dataclass(frozen=True)
class FeedbackReceipt:
    request: ActionRequest
    observation_event: str
    actual: str
    outcome: str
    prediction_error: float
    prediction_radius: float
    evidence_status: str


class RecurrentSession:
    """Propose one action; wait for fresh external feedback; then plan again.

    The state is replaced only by measured activity, including unexpected
    destinations. It does not self-execute, use hidden graph queries or
    silently reset uncertainty on an imagined node.
    """
    def __init__(self, planner, ledger, observation, goal, *, allow_probe=False,
                 budget=SearchBudget(), max_attempts=64, max_energy=64.,
                 max_total_expansions=65536, max_total_generated=262144,
                 max_total_potential_scans=262144, max_total_integration_macs=2_000_000,
                 unknown_penalty=.75, use_potential=True, frontier_only=False,max_observation_error=.05):
        planner._check(ledger)
        c=planner.catalog
        if (not isinstance(observation,StateObservation) or observation.scope!=c.scope
                or not _id(observation.observer) or goal not in c.positions
                or not all(_int(x) for x in (max_attempts,max_total_expansions,max_total_generated,
                                             max_total_potential_scans,max_total_integration_macs))
                or not _nonnegative(max_energy) or not _nonnegative(unknown_penalty)
                or not _nonnegative(max_observation_error) or not _nonnegative(observation.uncertainty)
                or observation.uncertainty>max_observation_error):
            raise ValueError("invalid recurrent session parameters")
        x=c.measure(observation.node,observation.local_state,observation.uncertainty)
        ledger.start(observation.event_id)
        self.planner=planner;self.ledger=ledger;self.goal=goal;self.allow_probe=allow_probe
        self.state=x;self.node=observation.node;self.radius=float(observation.uncertainty)
        self.initial_event=observation.event_id;self.budget=budget
        self.max_attempts=max_attempts;self.max_energy=float(max_energy)
        self.max_total_expansions=max_total_expansions;self.max_total_generated=max_total_generated
        self.max_total_potential_scans=max_total_potential_scans
        self.max_total_integration_macs=max_total_integration_macs
        self.unknown_penalty=unknown_penalty;self.use_potential=use_potential
        self.frontier_only=frontier_only;self.max_observation_error=float(max_observation_error)
        self.expansions=self.generated=self.potential_scans=self.integration_macs=0
        self.energy=0.;self.pending=None;self._history=[];self._plans=[];self.conflict=False

    @property
    def history(self):return tuple(self._history)

    @property
    def plans(self):return tuple(self._plans)

    def _budget(self):
        b=self.budget
        remaining=lambda per,cap,used:max(0,min(per,cap-used))
        return replace(b,max_steps=min(b.max_steps,self.max_attempts-len(self.history)),
                       max_energy=min(b.max_energy,max(0.,self.max_energy-self.energy)),
                       max_expansions=remaining(b.max_expansions,self.max_total_expansions,self.expansions),
                       max_generated=remaining(b.max_generated,self.max_total_generated,self.generated),
                       max_potential_scans=remaining(b.max_potential_scans,self.max_total_potential_scans,self.potential_scans),
                       max_integration_macs=remaining(b.max_integration_macs,self.max_total_integration_macs,self.integration_macs))

    def decide(self):
        c=self.planner.catalog
        if self.pending is not None:return Decision("awaiting_observation",self.pending,None)
        if self.conflict:return Decision("evidence_conflict",None,None)
        if self.node==self.goal:return Decision("goal_observed",None,None)
        if len(self.history)>=self.max_attempts or self.ledger.remaining<=0:
            return Decision("attempt_or_receipt_budget",None,None)
        b=self._budget()
        if not b.max_expansions or not b.max_generated or not b.max_steps or b.max_energy<=0:
            return Decision("session_budget",None,None)
        result=self.planner.search(self.ledger,self.node,self.goal,state=self.state,start_radius=self.radius,
                                   budget=b,unknown_penalty=self.unknown_penalty,alternatives=1,
                                   allow_unknown=self.allow_probe and not self.frontier_only,
                                   use_potential=self.use_potential and not self.frontier_only)
        self._plans.append(result)
        self.expansions+=result.expansions;self.generated+=result.generated
        self.potential_scans+=result.potential_scans;self.integration_macs+=result.integration_macs
        r=expected=None;kind=None
        if result.hypotheses:
            e=result.hypotheses[0].edges[0]
            r,expected=e.relation,e.destination
            kind="observed_step" if e.evidence=="observed" else "probe"
            if kind=="probe" and result.hypotheses[0].integration.prefix<1:expected=None
        elif self.allow_probe:
            f_budget=replace(self._budget(),max_expansions=min(self._budget().max_expansions,max(0,b.max_expansions-result.expansions)),
                             max_generated=min(self._budget().max_generated,max(0,b.max_generated-result.generated)))
            f,ex,gen=self.planner.frontier(self.ledger,self.node,self.goal,budget=f_budget,
                                          geometric=not self.frontier_only)
            self.expansions+=ex;self.generated+=gen
            if f is not None:
                path,_,r,target=f
                if path:
                    r,expected=path[0].relation,path[0].destination;kind="observed_step"
                else:
                    expected=target;kind="probe"
        if r is None:return Decision("no_supported_route",None,result)
        if kind=="probe" and not self.allow_probe:return Decision("observation_required",None,result)
        if c.costs[r]>self._budget().max_energy:return Decision("energy_budget",None,result)
        # Budget for evaluation of the next actual observation's residual.
        # Charge before issuing, even if the caller never returns evidence.
        m=c.bank.model(r).operator.macs+c.bank.dim+c.frame.macs
        if m>self.max_total_integration_macs-self.integration_macs:
            return Decision("integration_budget",None,result)
        self.integration_macs+=m
        req=ActionRequest(_hash(c.scope,self.initial_event,len(self.history),self.ledger.version,self.node,r),
                          c.scope,self.node,r,expected,kind,self.ledger.version)
        self.pending=req
        return Decision("observation_requested",req,result)

    def accept(self, feedback):
        if not isinstance(feedback,Feedback) or self.pending is None:
            raise ValueError("no matching pending request")
        q=self.pending;o=feedback.observation;c=self.planner.catalog
        if (not isinstance(o,StateObservation) or o.scope!=q.scope
                or feedback.request_id!=q.request_id or feedback.source!=q.source
                or feedback.relation!=q.relation or not _id(o.observer)
                or feedback.outcome not in ("traversed","blocked")
                or not _nonnegative(o.uncertainty) or o.uncertainty>self.max_observation_error
                or (feedback.outcome=="blocked" and o.node!=q.source)):
            raise ValueError("feedback does not match pending intent")
        observed=c.measure(o.node,o.local_state,o.uncertainty)
        self.ledger._fresh(o.event_id)
        m=c.bank.model(q.relation)
        predicted=m.operator.apply(self.state)
        radius=m.operator.lipschitz*self.radius+m.error_radius
        error=float(np.linalg.norm(predicted-observed))
        evidence=self.ledger.record(EdgeReceipt(q.scope,o.event_id,o.observer,q.source,q.relation,
                                                o.node,feedback.outcome,q.request_id))
        receipt=FeedbackReceipt(q,o.event_id,o.node,feedback.outcome,error,radius,evidence.status)
        self._history.append(receipt);self.energy+=c.costs[q.relation]
        self.node=o.node;self.state=observed;self.radius=float(o.uncertainty)
        self.pending=None
        self.conflict=evidence.status=="conflict"
        return receipt


@dataclass(frozen=True)
class RouteEngram:
    scope: str
    ledger_version: int
    source: str
    destination: str
    edges: tuple[PlanEdge,...]
    compiled: object

    def valid(self, ledger):
        # A later unrelated event needn't invalidate the engram. Each edge and
        # all original supporting event IDs must remain non-conflicted.
        if self.scope!=ledger.catalog.scope:return False
        for e in self.edges:
            current=ledger.edge(e.source,e.relation)
            if (current is None or current.status!="observed" or current.destination!=e.destination
                    or not set(e.event_ids).issubset(current.event_ids)):
                return False
        return True


def consolidate_traversal(session, *, max_rank=12, max_steps=64, tolerance=.02):
    """Compile a witnessed successful chain, not an imagined plan.

    Blocked no-ops are omitted from the executed traversed chain. A model
    inconsistent with the observed path cannot be consolidated. The result
    is still an operator cache, never a permission to execute a macro.
    """
    if not _nonnegative(tolerance) or session.node!=session.goal or session.conflict or session.pending:
        return None
    c=session.planner.catalog
    traversed=[o for o in session.history if o.outcome=="traversed"]
    if not traversed or len(traversed)>max_steps:return None
    edges=[]
    for o in traversed:
        q=o.request;ev=session.ledger.edge(q.source,q.relation)
        if (ev is None or ev.status!="observed" or ev.destination!=o.actual
                or o.observation_event not in ev.event_ids or q.expected!=o.actual or o.prediction_error>tolerance
                or (edges and edges[-1].destination!=q.source)):
            return None
        edges.append(PlanEdge(q.source,q.relation,o.actual,"observed",(o.observation_event,)))
    cp=compile_path(c.bank,[e.relation for e in edges],max_rank=max_rank,max_steps=max_steps)
    if cp is None:return None
    x=c.anchor(edges[0].source);y=c.anchor(edges[-1].destination)
    error=float(np.linalg.norm(cp.operator.apply(x)-y))
    if error>tolerance:return None
    return RouteEngram(c.scope,session.ledger.version,edges[0].source,edges[-1].destination,
                       tuple(edges),cp)


@dataclass(frozen=True)
class InspectionRequest:
    request_id: str
    scope: str
    source: str
    relation: str
    expected: str | None
    ledger_version: int


@dataclass(frozen=True)
class InspectionDecision:
    status: str
    request: InspectionRequest | None
    plan: SearchResult | None


class ActiveInspection:
    """Optional independent non-mutating transition sensing.

    Requires a caller-enabled sensor that can inspect a specific outgoing
    transition at a node reachable by already observed prefixes (possibly
    remote). This is a stronger observation interface than traversal alone.
    No sensor is implemented or simulated inside the planner. Every inspection
    is counted, bound to one pending request, and NEVER advances the organism.
    An evidence path is a readiness result, not a goal observation.
    """
    def __init__(self, planner, ledger, source, goal, *, session_id,
                 enabled=False, max_inspections=48, inspection_cost=1.,
                 max_sensor_energy=48., budget=SearchBudget(),
                 max_total_expansions=65536,max_total_generated=262144,
                 max_total_potential_scans=262144,max_total_integration_macs=2_000_000,
                 unknown_penalty=None,use_geometry=True):
        planner._check(ledger)
        c=planner.catalog
        if unknown_penalty is None:unknown_penalty=budget.max_energy+1.
        if (source not in c.positions or goal not in c.positions or not _id(session_id)
                or not all(_int(x) for x in (max_inspections,max_total_expansions,
                                             max_total_generated,max_total_potential_scans,
                                             max_total_integration_macs))
                or not _nonnegative(inspection_cost) or inspection_cost<=0
                or not _nonnegative(max_sensor_energy) or not _nonnegative(unknown_penalty)):
            raise ValueError("invalid active inspection parameters")
        self.planner=planner;self.ledger=ledger;self.source=source;self.goal=goal
        self.session_id=session_id;self.enabled=enabled;self.budget=budget;self.use_geometry=use_geometry
        self.max_inspections=max_inspections;self.inspection_cost=float(inspection_cost)
        self.max_sensor_energy=float(max_sensor_energy);self.unknown_penalty=unknown_penalty
        self.max_total_expansions=max_total_expansions;self.max_total_generated=max_total_generated
        self.max_total_potential_scans=max_total_potential_scans
        self.max_total_integration_macs=max_total_integration_macs
        self.expansions=self.generated=self.potential_scans=self.integration_macs=0
        self.inspections=0;self.sensor_energy=0.;self.pending=None;self.conflict=False

    def _budget(self):
        b=self.budget
        remaining=lambda per,cap,used:max(0,min(per,cap-used))
        return replace(b,max_expansions=remaining(b.max_expansions,self.max_total_expansions,self.expansions),
                       max_generated=remaining(b.max_generated,self.max_total_generated,self.generated),
                       max_potential_scans=remaining(b.max_potential_scans,self.max_total_potential_scans,self.potential_scans),
                       max_integration_macs=remaining(b.max_integration_macs,self.max_total_integration_macs,self.integration_macs))

    def decide(self):
        if self.pending is not None:return InspectionDecision("awaiting_inspection",self.pending,None)
        if self.conflict:return InspectionDecision("evidence_conflict",None,None)
        if self.source==self.goal:return InspectionDecision("source_equals_goal",None,None)
        b=self._budget()
        if not b.max_expansions or not b.max_generated:return InspectionDecision("search_budget",None,None)
        result=self.planner.search(self.ledger,self.source,self.goal,budget=b,alternatives=1,
                                   unknown_penalty=self.unknown_penalty,allow_unknown=self.enabled and self.use_geometry,
                                   use_potential=self.use_geometry)
        self.expansions+=result.expansions;self.generated+=result.generated
        self.potential_scans+=result.potential_scans;self.integration_macs+=result.integration_macs
        if result.hypotheses and result.hypotheses[0].unknown==0:
            return InspectionDecision("evidence_path_ready",None,result)
        if not self.enabled:return InspectionDecision("sensor_disabled",None,result)
        if (self.inspections>=self.max_inspections or self.ledger.remaining<=0
                or self.sensor_energy+self.inspection_cost>self.max_sensor_energy):
            return InspectionDecision("sensor_budget",None,result)
        if result.hypotheses:
            e=next(e for e in result.hypotheses[0].edges if e.evidence!="observed")
            source,relation,expected=e.source,e.relation,e.destination
        else:
            rb=self._budget()
            rb=replace(rb,max_expansions=min(rb.max_expansions,max(0,b.max_expansions-result.expansions)),
                       max_generated=min(rb.max_generated,max(0,b.max_generated-result.generated)))
            f,ex,gen=self.planner.frontier(self.ledger,self.source,self.goal,budget=rb,geometric=self.use_geometry)
            self.expansions+=ex;self.generated+=gen
            if f is None:return InspectionDecision("no_supported_route",None,result)
            _,source,relation,expected=f
        if self.ledger.edge(source,relation) is not None:
            raise RuntimeError("inspection must target genuinely unobserved edge")
        c=self.planner.catalog
        req=InspectionRequest(_hash("inspect",c.scope,self.session_id,self.inspections,
                                    self.ledger.version,source,relation),
                              c.scope,source,relation,expected,self.ledger.version)
        self.pending=req;self.sensor_energy+=self.inspection_cost;self.inspections+=1
        return InspectionDecision("inspection_requested",req,result)

    def accept(self, receipt):
        q=self.pending
        if (q is None or not isinstance(receipt,EdgeReceipt) or receipt.kind!="independent_inspection"
                or receipt.request_id!=q.request_id or receipt.scope!=q.scope
                or receipt.source!=q.source or receipt.relation!=q.relation):
            raise ValueError("inspection receipt does not match pending intent")
        edge=self.ledger.record(receipt)
        self.pending=None
        self.conflict=edge.status=="conflict"
        return edge
