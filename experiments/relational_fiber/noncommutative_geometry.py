"""RFC-04: directional, order-sensitive, bounded relational transport.

Transient states, not stored anchors, are transformed. Observed labeled
transitions train operators. A predicted endpoint is never an asserted edge,
inverse relation, intervention, or causal proof. Row-vector convention.
"""
from dataclasses import dataclass, field, replace
from hashlib import sha256
from collections import defaultdict
from itertools import product
from types import MappingProxyType
import numpy as np

from connectome import RelationalFiberConnectome
from contextual_manifolds import MetricView
from emergent_roles import _frozen, _matrix


def _vectors(x,dim):
    a=np.asarray(x,dtype=float)
    if a.ndim<1 or a.shape[-1]!=dim or not np.isfinite(a).all() or (a.size and np.max(np.abs(a))>1e8):
        raise ValueError("invalid bounded state coordinates")
    return a


def _span(axes,dim):
    if not axes:
        return np.empty((dim,0))
    x=np.concatenate(axes,axis=1)
    if not x.shape[1]:
        return np.empty((dim,0))
    u,s,_=np.linalg.svd(x,full_matrices=False)
    return u[:,s>1e-9]


@dataclass(frozen=True)
class MetricFrame:
    """Principal SPD square root/inverse root, represented on a small span.

    Frames share a caller-supplied coordinate lineage. They do not learn an
    arbitrary gauge alignment. The source-attributed space ID is not a proof
    that external state vectors use compatible coordinates.
    """
    space: str
    context_ref: str
    axes: np.ndarray
    eigenvalues: np.ndarray
    fingerprint: str=field(init=False)
    _sqrt_delta: np.ndarray=field(init=False,repr=False,compare=False)
    _inverse_delta: np.ndarray=field(init=False,repr=False,compare=False)

    def __post_init__(self):
        u=np.asarray(self.axes,dtype=float); e=np.asarray(self.eigenvalues,dtype=float)
        if (not isinstance(self.space,str) or not self.space or not isinstance(self.context_ref,str)
                or not self.context_ref or u.ndim!=2 or not u.shape[0]
                or e.shape!=(u.shape[1],) or not np.isfinite(u).all() or not np.isfinite(e).all()
                or np.any(e<.2-1e-8) or np.any(e>9.+1e-8)
                or not np.allclose(u.T@u,np.eye(len(e)),atol=1e-8,rtol=0)):
            raise ValueError("invalid bounded SPD frame")
        u,e=_frozen(u),_frozen(np.clip(e,.2,9.))
        object.__setattr__(self,"axes",u);object.__setattr__(self,"eigenvalues",e)
        object.__setattr__(self,"_sqrt_delta",_frozen(np.sqrt(e)-1.))
        object.__setattr__(self,"_inverse_delta",_frozen(e**(-.5)-1.))
        h=sha256(repr((self.space,self.context_ref,u.shape)).encode())
        h.update(u.tobytes());h.update(e.tobytes())
        object.__setattr__(self,"fingerprint",h.hexdigest())

    @property
    def dim(self):
        return self.axes.shape[0]

    @property
    def rank(self):
        return len(self.eigenvalues)

    @property
    def macs(self):
        return (2*self.dim+1)*self.rank

    @classmethod
    def identity(cls,dim,space):
        if type(dim) is not int or dim<1:
            raise ValueError("positive dimension required")
        return cls(space,"euclidean",np.empty((dim,0)),np.empty(0))

    @classmethod
    def from_view(cls,view:MetricView,space):
        """Draw principal roots directly from RFC-03 low-rank chart factors."""
        axes=[c.metric.axes for c,w in zip(view.charts,view.weights)
              if view.strength*w and c.metric.rank]
        u=_span(axes,view.dim)
        small=np.zeros((u.shape[1],u.shape[1]))
        for c,w in zip(view.charts,view.weights):
            if view.strength*w:
                p=u.T@c.metric.axes
                small=small+view.strength*w*(p*c.metric.delta)@p.T
        if len(small):
            e,v=np.linalg.eigh(small)
            keep=np.abs(e)>1e-12
            e,u=1+e[keep],u@v[:,keep]
        else:
            e=np.empty(0)
        ref=repr((view.snapshot,tuple((c.chart_id,c.revision,w) for c,w in zip(view.charts,view.weights)),
                  view.strength,view.residual))
        return cls(space,sha256(ref.encode()).hexdigest(),u,e)

    def _apply(self,x,inverse):
        a=_vectors(x,self.dim)
        root=self._inverse_delta if inverse else self._sqrt_delta
        return a+((a@self.axes)*root)@self.axes.T

    def canonical(self,x):
        return self._apply(x,False)

    def local(self,x):
        return self._apply(x,True)

    def dense(self):
        return np.eye(self.dim)+(self.axes*(self.eigenvalues-1))@self.axes.T


def transport_frames(x,source:MetricFrame,destination:MetricFrame):
    if (source.dim,source.space)!=(destination.dim,destination.space):
        raise ValueError("incompatible coordinate lineage")
    return destination.local(source.canonical(x))


@dataclass(frozen=True)
class LowRankOperator:
    """T(x)=x + (x U)(B-I)U^T; B orthogonal or nonexpansive.

    In the common canonical coordinates, the untouched complement is identity.
    Nonexpansion is global, not an empirical average. No automatic inverse
    relation is exposed, even when the map is invertible mathematically.
    """
    axes: np.ndarray
    core: np.ndarray
    mode: str
    _delta: np.ndarray=field(init=False,repr=False,compare=False)
    _lipschitz: float=field(init=False,repr=False,compare=False)

    def __post_init__(self):
        u=np.asarray(self.axes,dtype=float);b=np.asarray(self.core,dtype=float)
        if (u.ndim!=2 or not u.shape[0] or b.shape!=(u.shape[1],u.shape[1])
                or self.mode not in ("isometry","dissipative","fused")
                or not np.isfinite(u).all() or not np.isfinite(b).all()
                or not np.allclose(u.T@u,np.eye(u.shape[1]),atol=1e-8,rtol=0)):
            raise ValueError("invalid operator factorization")
        s=np.linalg.svd(b,compute_uv=False)
        if (len(s) and (s.max()>1.+1e-8 or
                        (self.mode=="isometry" and not np.allclose(s,1.,atol=1e-8,rtol=0)))):
            raise ValueError("operator violates global stability")
        object.__setattr__(self,"axes",_frozen(u));object.__setattr__(self,"core",_frozen(b))
        object.__setattr__(self,"_delta",_frozen(b-np.eye(len(b))))
        object.__setattr__(self,"_lipschitz",max(1. if u.shape[1]<u.shape[0] else 0.,
                                                float(s.max()) if len(s) else 0.))

    @property
    def rank(self):
        return self.axes.shape[1]

    @property
    def dim(self):
        return self.axes.shape[0]

    @property
    def macs(self):
        return 2*self.dim*self.rank+self.rank**2

    @property
    def lipschitz(self):
        return self._lipschitz

    def apply(self,x):
        a=_vectors(x,self.dim)
        z=a@self.axes
        return a+(z@self._delta)@self.axes.T

    def dense(self):
        return np.eye(self.dim)+self.axes@self._delta@self.axes.T

    def restrict(self,span):
        p=span.T@self.axes
        return np.eye(span.shape[1])+p@self._delta@p.T


@dataclass(frozen=True)
class Transitions:
    relation: str
    source: np.ndarray
    target: np.ndarray
    events: tuple[str,...]
    source_frame: MetricFrame
    target_frame: MetricFrame

    def __post_init__(self):
        if not isinstance(self.relation,str) or not self.relation:
            raise ValueError("explicit relation ID required")
        if ((self.source_frame.dim,self.source_frame.space)!=(self.target_frame.dim,self.target_frame.space)):
            raise ValueError("incompatible frame lineages")
        a,b=_matrix(self.source,self.source_frame.dim),_matrix(self.target,self.target_frame.dim)
        _vectors(a,self.source_frame.dim);_vectors(b,self.target_frame.dim)
        ids=tuple(self.events)
        if len(a)!=len(b) or len(a)!=len(ids) or len(set(ids))!=len(ids) or any(
                not isinstance(e,str) or not e for e in ids):
            raise ValueError("one unique independent event ID per paired transition")
        object.__setattr__(self,"events",ids)
        object.__setattr__(self,"source",_frozen(a));object.__setattr__(self,"target",_frozen(b))

    def canonical_pairs(self):
        return self.source_frame.canonical(self.source),self.target_frame.canonical(self.target)


@dataclass(frozen=True)
class RelationModel:
    relation: str
    operator: LowRankOperator
    error_radius: float
    train_support: int
    rank_support: int
    radius_support: int
    identity_gain: float
    null_gain: float
    validation_mse: float


def _mse(a,b):
    return float(np.mean(np.sum((a-b)**2,axis=1)))


def _fit_relation(relation,x,y,c,d,ids,*,max_rank,min_gain):
    # Independent calibration partitions: rank/family selection and empirical
    # radius. Hash order avoids grouping whole source/target contexts by ID.
    order=np.asarray(sorted(range(len(ids)),key=lambda i:sha256(ids[i].encode()).digest()))
    split=len(order)//2
    v,w=c[order[:split]],d[order[:split]]
    rc,rd=c[order[split:]],d[order[split:]]
    base=_mse(v,w);null=_mse(np.broadcast_to(y.mean(axis=0),w.shape),w)
    if min(base,null)<=1e-12:
        return None
    diff=y-x
    vals,axes=np.linalg.eigh(diff.T@diff/len(x))
    axes=axes[:,np.argsort(vals)[::-1]]
    options=[]
    for rank in range(1,min(max_rank,x.shape[1])+1):
        u=axes[:,:rank]; a=x@u;b=y@u
        left,_,right=np.linalg.svd(a.T@b,full_matrices=False)
        ortho=left@right
        gram=a.T@a/len(a)
        # Numerical ridge scales with observed energy. Constrained projection
        # of singular values gives a nonexpansive, not arbitrary, affine fit.
        ridge=max(1e-10,1e-5*float(np.trace(gram))/rank)
        ls=np.linalg.solve(gram+ridge*np.eye(rank),a.T@b/len(a))
        l,s,r=np.linalg.svd(ls,full_matrices=False);con=(l*np.minimum(s,1.))@r
        for mode,core in (("isometry",ortho),("dissipative",con)):
            op=LowRankOperator(u,core,mode)
            options.append((_mse(op.apply(v),w),rank,mode,op))
    best=min(a[0] for a in options)
    tolerance=max(1e-11,.002*base)
    loss,_,_,op=min((a for a in options if a[0]<=best+tolerance),
                    key=lambda a:(a[1],a[2]!="isometry",a[0]))
    gain=1-loss/base;null_gain=1-loss/null
    if not (gain>=min_gain and null_gain>=min_gain):
        return None
    errors=np.linalg.norm(op.apply(rc)-rd,axis=1)
    # Empirical residual bound, not a simultaneous statistical coverage claim.
    radius=max(1e-8,float(np.quantile(errors,.99))*1.05)
    return RelationModel(relation,op,radius,len(x),len(v),len(rc),gain,null_gain,loss)


def _validate_batches(train,cal,space=None,dim=None):
    if not train or not cal:
        raise ValueError("train and independent calibration required")
    if space is None:space=train[0].source_frame.space
    if dim is None:dim=train[0].source_frame.dim
    seen=set()
    for b in (*train,*cal):
        if (b.source_frame.space,b.source_frame.dim)!=(space,dim):
            raise ValueError("incompatible operator coordinate lineage")
        if seen&set(b.events):
            raise ValueError("disjoint event IDs required")
        seen.update(b.events)
    return space,dim,frozenset(seen)


def _groups(batches):
    out=defaultdict(list)
    for b in batches:out[b.relation].append(b)
    return out


def _concat(batches):
    pairs=[b.canonical_pairs() for b in batches]
    return np.concatenate([p[0] for p in pairs]),np.concatenate([p[1] for p in pairs]),sum((b.events for b in batches),())


@dataclass(frozen=True)
class TransportBank:
    space: str
    dim: int
    models: tuple[RelationModel,...]
    seen_events: frozenset[str]
    max_rank: int
    max_relations: int
    min_train: int
    min_cal: int
    min_gain: float
    version: int=0
    snapshot: str=field(init=False)
    _by_relation: object=field(init=False,repr=False,compare=False)

    def __post_init__(self):
        if not self.models or len(self.models)>self.max_relations:
            raise ValueError("empty or over-budget operator bank")
        if len({m.relation for m in self.models})!=len(self.models):
            raise ValueError("duplicate relation IDs")
        if any(m.operator.dim!=self.dim for m in self.models):
            raise ValueError("coordinate dimension mismatch")
        h=sha256(repr((self.space,self.dim,self.version,self.max_rank,self.max_relations,
                       self.min_train,self.min_cal,self.min_gain,sorted(self.seen_events))).encode())
        for m in self.models:
            h.update(repr((m.relation,m.operator.mode,m.operator.axes.shape,m.error_radius,
                           m.train_support,m.rank_support,m.radius_support,m.identity_gain,
                           m.null_gain,m.validation_mse)).encode())
            h.update(m.operator.axes.tobytes());h.update(m.operator.core.tobytes())
        object.__setattr__(self,"snapshot",h.hexdigest())
        object.__setattr__(self,"_by_relation",MappingProxyType({m.relation:m for m in self.models}))

    @property
    def relations(self):
        return tuple(m.relation for m in self.models)

    def model(self,relation):
        return self._by_relation.get(relation)

    @staticmethod
    def _learn(train,cal,*,budget,max_rank,min_train,min_cal,min_gain,exclude=()):
        tg,cg=_groups(train),_groups(cal)
        out=[]
        for r in sorted((set(tg)&set(cg))-set(exclude)):
            if len(out)>=budget:break
            x,y,_=_concat(tg[r]);c,d,ids=_concat(cg[r])
            if len(x)<min_train or len(c)<min_cal:continue
            m=_fit_relation(r,x,y,c,d,ids,max_rank=max_rank,min_gain=min_gain)
            if m is not None:out.append(m)
        return tuple(out)

    @classmethod
    def learn(cls,train,cal,*,max_rank=6,max_relations=16,min_train=64,min_cal=40,min_gain=.03):
        train,cal=tuple(train),tuple(cal)
        space,dim,seen=_validate_batches(train,cal)
        if (type(max_rank) is not int or max_rank<1 or type(max_relations) is not int or max_relations<1
                or type(min_train) is not int or min_train<3 or type(min_cal) is not int or min_cal<8
                or not 0<min_gain<1):
            raise ValueError("invalid operator learning budgets")
        models=cls._learn(train,cal,budget=max_relations,max_rank=max_rank,min_train=min_train,
                          min_cal=min_cal,min_gain=min_gain)
        if not models:
            raise ValueError("no independently supported operator")
        return cls(space,dim,models,seen,max_rank,max_relations,min_train,min_cal,min_gain)

    def extend(self,train,cal):
        """Append new independently validated relation IDs; never revise old ones."""
        train,cal=tuple(train),tuple(cal)
        _,_,seen=_validate_batches(train,cal,self.space,self.dim)
        if seen&self.seen_events or len(self.models)>=self.max_relations:
            return self
        models=self._learn(train,cal,budget=self.max_relations-len(self.models),max_rank=self.max_rank,
                           min_train=self.min_train,min_cal=self.min_cal,min_gain=self.min_gain,
                           exclude=self.relations)
        if not models:return self
        return replace(self,models=self.models+models,seen_events=self.seen_events|seen,version=self.version+1)


@dataclass(frozen=True)
class Hop:
    relation: str
    target_frame: MetricFrame|None


@dataclass(frozen=True)
class Checkpoint:
    """Fresh external observation at an interior route step, not a model guess.

    The caller must attest the observed state and uncertainty. This layer
    cannot establish external truth from an event ID or status string.
    """
    step: int
    event_id: str
    source: str
    frame: MetricFrame
    observed: np.ndarray
    uncertainty: float

    def __post_init__(self):
        a=_vectors(self.observed,self.frame.dim)
        if (type(self.step) is not int or self.step<1 or a.ndim!=1
                or not isinstance(self.event_id,str) or not self.event_id
                or not isinstance(self.source,str) or not self.source
                or not np.isfinite(self.uncertainty) or self.uncertainty<0):
            raise ValueError("invalid independent observed checkpoint")
        object.__setattr__(self,"observed",_frozen(a))


@dataclass(frozen=True)
class StepReceipt:
    relation: str
    source_frame: str
    target_frame: str
    error_radius: float
    canonical_norm: float
    macs: int
    observation_event: str|None=None
    observation_source: str|None=None
    innovation: float|None=None
    pre_observation_radius: float|None=None


@dataclass(frozen=True)
class RoutePrediction:
    status: str
    reason: str
    snapshot: str
    space: str
    source_frame: str
    target_frame: str|None
    canonical: np.ndarray|None
    local: np.ndarray|None
    error_radius: float
    macs: int
    receipts: tuple[StepReceipt,...]


def execute_route(bank:TransportBank,state,source_frame:MetricFrame|None,hops,
                  *,max_steps=128,max_macs=1_000_000,max_error=.75,checkpoints=()):
    """Fused canonical transport; intermediate frame changes cancel exactly.

    No snapping to entity anchors. If a budget or evidence gate fails, no
    endpoint is returned. The error recursion is conditional on calibrated
    single-step radii actually holding; no long-horizon coverage guarantee.
    """
    if (type(max_steps) is not int or max_steps<0 or type(max_macs) is not int or max_macs<0
            or not np.isfinite(max_error) or max_error<=0):
        raise ValueError("invalid route budget")
    seq=tuple(hops); x=None;spent=0;radius=0.;receipts=[]
    checks=tuple(checkpoints)
    if not all(isinstance(c,Checkpoint) for c in checks):
        raise ValueError("checkpoint must be a fresh observed receipt")
    source_id=source_frame.fingerprint if source_frame is not None else "unknown"
    frame=source_frame
    def reject(reason):
        return RoutePrediction("unknown",reason,bank.snapshot,bank.space,source_id,None,None,None,
                               radius,spent,tuple(receipts))
    if source_frame is None:return reject("unknown_context")
    if (frame.space,frame.dim)!=(bank.space,bank.dim):return reject("incompatible_coordinate_lineage")
    a=_vectors(state,bank.dim)
    if a.ndim!=1:raise ValueError("one starting state required")
    if len(seq)>max_steps:return reject("step_budget")
    if not all(isinstance(h,Hop) for h in seq):raise ValueError("invalid route")
    # Preflight the full ordered route; no partial computation for an unknown hop.
    for h in seq:
        if h.target_frame is None:return reject("unknown_context")
        if (h.target_frame.space,h.target_frame.dim)!=(bank.space,bank.dim):
            return reject("incompatible_coordinate_lineage")
        if bank.model(h.relation) is None:return reject("unsupported_relation")
    endpoint=seq[-1].target_frame if seq else source_frame
    # Interior only: a final observation would trivially reveal the answer.
    positions={c.step:c for c in checks}
    obs_ids={c.event_id for c in checks}
    if (len(positions)!=len(checks) or len(obs_ids)!=len(checks)
            or obs_ids&bank.seen_events or any(not 1<=c.step<len(seq) for c in checks)):
        return reject("invalid_observation_provenance")
    for c in checks:
        if c.frame.fingerprint!=seq[c.step-1].target_frame.fingerprint or c.uncertainty>max_error:
            return reject("observation_frame_or_budget")
    models=tuple(bank.model(h.relation) for h in seq)
    total=source_frame.macs+endpoint.macs+sum(m.operator.macs for m in models)+sum(c.frame.macs for c in checks)
    if total>max_macs:return reject("compute_budget")
    x=frame.canonical(a);spent=frame.macs
    for step,(h,model) in enumerate(zip(seq,models),1):
        radius=model.operator.lipschitz*radius+model.error_radius
        if radius>max_error:return reject("uncertainty_budget")
        x=model.operator.apply(x);spent+=model.operator.macs
        c=positions.get(step);innovation=None;pre=None
        if c is not None:
            observed=c.frame.canonical(c.observed);spent+=c.frame.macs
            innovation=float(np.linalg.norm(x-observed));pre=radius
            if innovation>radius+c.uncertainty+1e-10:
                return reject("observation_conflict")
            # Substitute independently measured transient state, never nearest
            # model-predicted anchor. The measurement radius is caller-attested.
            x=observed;radius=c.uncertainty
        receipts.append(StepReceipt(h.relation,frame.fingerprint,h.target_frame.fingerprint,radius,
                                    float(np.linalg.norm(x)),spent,
                                    c.event_id if c else None,c.source if c else None,innovation,pre))
        frame=h.target_frame
    local=frame.local(x);spent+=frame.macs
    return RoutePrediction("geometric_candidate","transport_only",bank.snapshot,bank.space,source_id,
                           frame.fingerprint,_frozen(x),_frozen(local),radius,spent,tuple(receipts))


@dataclass(frozen=True)
class RouteHit:
    destination: str|None
    reason: str
    distance: float|None
    gap: float|None
    snapshot: str
    status: str


def rank_endpoint(index:RelationalFiberConnectome,prediction:RoutePrediction,
                  frame:MetricFrame,candidates,*,require_margin=True,slack=.005):
    """Resolve a geometric endpoint among supplied known anchors, not graph truth."""
    def unknown(reason,d=None,gap=None):
        return RouteHit(None,reason,d,gap,prediction.snapshot,"unknown")
    if not np.isfinite(slack) or slack<0:raise ValueError("invalid retrieval slack")
    if prediction.status!="geometric_candidate" or prediction.canonical is None:return unknown(prediction.reason)
    if frame.fingerprint!=prediction.target_frame or frame.space!=prediction.space or index.dim!=frame.dim:
        return unknown("frame_mismatch")
    ids=tuple(sorted(set(candidates)))
    if not ids:return unknown("empty_candidate_set")
    states=frame.canonical(np.asarray([index.anchor(i) for i in ids],dtype=float))
    d=np.linalg.norm(states-prediction.canonical,axis=1)
    order=np.argsort(d,kind="stable")
    j=order[0];gap=float(d[order[1]]-d[j]) if len(order)>1 else float("inf")
    dist=float(d[j])
    # Even unguarded ranking must not invent a unique destination from a tie.
    if len(order)>1 and gap<=1e-10:return unknown("coordinate_collision",dist,gap)
    if require_margin:
        if len(order)<2:return unknown("no_competing_candidate",dist,gap)
        uncertainty=prediction.error_radius+slack
        if dist>uncertainty:return unknown("outside_calibrated_radius",dist,gap)
        if gap<=2*uncertainty:return unknown("ambiguous_endpoint",dist,gap)
    return RouteHit(ids[j],"nearest_geometric_candidate",dist,gap,prediction.snapshot,"geometric_candidate")


@dataclass(frozen=True)
class CompiledPath:
    snapshot: str
    relations: tuple[str,...]
    operator: LowRankOperator
    sequential_macs: int
    error_radius: float


def compile_path(bank,relations,*,max_rank=12,max_steps=128):
    """Fuse a reusable path in its joint active span, not a dense D×D product.

    Precomputation has a cost; report projection MACs, not wall-clock speed.
    The compiled operator is valid only for this exact bank snapshot/path.
    """
    seq=tuple(relations)
    if type(max_rank) is not int or max_rank<0 or type(max_steps) is not int or max_steps<0:
        raise ValueError("invalid compilation budget")
    if len(seq)>max_steps:return None
    models=[bank.model(r) for r in seq]
    if any(m is None for m in models):return None
    u=_span([m.operator.axes for m in models],bank.dim)
    if u.shape[1]>max_rank:return None
    b=np.eye(u.shape[1]);radius=0.
    for m in models:
        b=b@m.operator.restrict(u)
        radius=m.operator.lipschitz*radius+m.error_radius
    op=LowRankOperator(u,b,"fused")
    return CompiledPath(bank.snapshot,seq,op,sum(m.operator.macs for m in models),radius)


def commutator_norm(a:LowRankOperator,b:LowRankOperator):
    """Order asymmetry in the joint active span; dense ambient product avoided."""
    if a.dim!=b.dim:raise ValueError("operator dimension mismatch")
    u=_span([a.axes,b.axes],a.dim)
    x,y=a.restrict(u),b.restrict(u)
    return float(np.linalg.norm(x@y-y@x,ord="fro"))


@dataclass(frozen=True)
class CycleCandidate:
    relations: tuple[str,...]
    residual_frobenius: float
    snapshot: str
    status: str="geometric_candidate"


def discover_cycles(bank:TransportBank,relations,*,max_depth=6,max_words=128,tolerance=.005):
    """Bounded operator-level loop closure search, never an asserted cycle.

    No graph adjacency or hidden group multiplication table needed. Does
    not collapse identities, substitute words or authorize inverse edges.
    """
    labels=tuple(sorted(set(relations)))
    if (not labels or type(max_depth) is not int or max_depth<1
            or type(max_words) is not int or max_words<1 or not np.isfinite(tolerance) or tolerance<0):
        raise ValueError("invalid cycle search budget")
    models=[bank.model(r) for r in labels]
    if any(m is None for m in models):return ()
    u=_span([m.operator.axes for m in models],bank.dim)
    operators={m.relation:m.operator.restrict(u) for m in models}
    identity=np.eye(u.shape[1]);out=[];visited=0
    for depth in range(1,max_depth+1):
        for word in product(labels,repeat=depth):
            if visited>=max_words:return tuple(out)
            visited+=1;b=identity.copy()
            for r in word:b=b@operators[r]
            error=float(np.linalg.norm(b-identity,ord="fro"))
            if error<=tolerance:out.append(CycleCandidate(word,error,bank.snapshot))
    return tuple(out)


def factorized_fiber_step(anchor_activity,role_activity,anchor_operator:LowRankOperator,
                          role_operator:LowRankOperator):
    """Apply separate directed operators to a virtual role × anchor fibre.

    Equivalent to a tensor-product operator without allocating the tensor.
    Both factors are transient activity; no underlying RFC-01/02 IDs change.
    This algebraic helper does not establish a role assignment or graph edge.
    """
    a,r=anchor_operator.apply(anchor_activity),role_operator.apply(role_activity)
    return _frozen(a),_frozen(r)
