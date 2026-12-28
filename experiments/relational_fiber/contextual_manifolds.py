"""RFC-03: evidence-gated local metric charts over immutable RFC fibres.

A chart is a bounded, positive-definite low-rank deformation of Euclidean
geometry. Context cues are observed before retrieval; preferences are fit
evidence, NOT assertions. No native wiring, chemistry or anchor mutation.
"""
from dataclasses import dataclass, field, replace
from hashlib import sha256
from itertools import combinations
import numpy as np

from connectome import RelationalFiberConnectome
from emergent_roles import RoleBank, _frozen, _matrix


@dataclass(frozen=True)
class Preferences:
    """One preference per independent event ID; reference, chosen, alternative.

    An alternative is a competing route, not a negated fact. Caller attests
    observations and provenance; this research API only checks ID separation.
    """
    cues: np.ndarray
    reference: np.ndarray
    preferred: np.ndarray
    alternative: np.ndarray
    events: tuple[str, ...]

    def __post_init__(self):
        c, a = _matrix(self.cues), _matrix(self.reference)
        p, n = _matrix(self.preferred,a.shape[1]), _matrix(self.alternative,a.shape[1])
        ids=tuple(self.events)
        if not len(c)==len(a)==len(p)==len(n)==len(ids):
            raise ValueError("unpaired preference rows")
        if len(set(ids))!=len(ids) or any(not isinstance(i,str) or not i for i in ids):
            raise ValueError("one unique independent event ID per preference")
        # Inputs in anchor coordinates. Reject unbounded magnitude, rather than
        # silently fit a metric on mixed coordinate systems.
        if any(np.max(np.abs(x))>1e6 for x in (c,a,p,n)):
            raise ValueError("unbounded features")
        for key,x in (("cues",c),("reference",a),("preferred",p),("alternative",n)):
            object.__setattr__(self,key,_frozen(x))
        object.__setattr__(self,"events",ids)

    @property
    def dim(self):
        return self.reference.shape[1]

    def __len__(self):
        return len(self.events)

    def subset(self,mask):
        indices=np.flatnonzero(mask) if np.asarray(mask).dtype==bool else np.asarray(mask,dtype=int)
        return Preferences(self.cues[indices],self.reference[indices],self.preferred[indices],
                           self.alternative[indices],tuple(self.events[i] for i in indices))

    def differences(self):
        return self.preferred-self.reference, self.alternative-self.reference


def _compatible(*batches, disjoint=True):
    if any((b.dim,b.cues.shape[1])!=(batches[0].dim,batches[0].cues.shape[1]) for b in batches):
        raise ValueError("incompatible coordinate spaces")
    if disjoint:
        seen=set()
        for b in batches:
            if seen & set(b.events):
                raise ValueError("disjoint event IDs required")
            seen.update(b.events)


@dataclass(frozen=True)
class LowRankMetric:
    axes: np.ndarray
    delta: np.ndarray

    def __post_init__(self):
        u=np.asarray(self.axes,dtype=float); d=np.asarray(self.delta,dtype=float)
        if (u.ndim!=2 or not u.shape[0] or d.shape!=(u.shape[1],)
                or not np.isfinite(u).all() or not np.isfinite(d).all()
                or np.any(d<-.80) or np.any(d>8.)
                or not np.allclose(u.T@u,np.eye(len(d)),atol=1e-8,rtol=0)):
            raise ValueError("orthonormal axes and bounded eigenvalue changes required")
        object.__setattr__(self,"axes",_frozen(u))
        object.__setattr__(self,"delta",_frozen(d))

    @property
    def dim(self):
        return self.axes.shape[0]

    @property
    def rank(self):
        return len(self.delta)

    @classmethod
    def identity(cls,dim):
        if type(dim) is not int or dim<1:
            raise ValueError("positive dimension required")
        return cls(np.empty((dim,0)),np.empty(0))

    def correction(self,differences):
        a=np.asarray(differences,dtype=float)
        if a.ndim<1 or a.shape[-1]!=self.dim or not np.isfinite(a).all() or (a.size and np.max(np.abs(a))>1e8):
            raise ValueError("invalid metric vectors")
        return ((a@self.axes)**2)@self.delta

    def squared(self,differences):
        a=np.asarray(differences,dtype=float)
        return np.maximum(0.,np.sum(a*a,axis=-1)+self.correction(a))

    def dense(self):
        """Audit/fit-only materialization; never required for retrieval."""
        return np.eye(self.dim)+(self.axes*self.delta)@self.axes.T

    @classmethod
    def from_dense(cls,matrix,max_rank):
        a=np.asarray(matrix,dtype=float)
        if (a.ndim!=2 or a.shape[0]!=a.shape[1] or not np.isfinite(a).all()
                or not np.allclose(a,a.T,atol=1e-8,rtol=0)
                or type(max_rank) is not int or max_rank<0):
            raise ValueError("invalid symmetric metric")
        eigen,u=np.linalg.eigh(a-np.eye(len(a)))
        order=np.argsort(np.abs(eigen))[::-1][:max_rank]
        order=order[np.abs(eigen[order])>1e-10]
        return cls(u[:,order],np.clip(eigen[order],-.80,8.))

    def preference_margins(self,batch):
        p,n=batch.differences()
        return self.squared(n)-self.squared(p)


def metrics(margins,temperature=.30):
    m=np.asarray(margins,dtype=float)
    return {"loss":float(np.mean(np.logaddexp(0.,-m/temperature))),
            "accuracy":float(np.mean(m>1e-10)),
            "ties":int(np.sum(np.abs(m)<=1e-10)),"rows":len(m)}


def fit_metric(train,cal,*,max_rank=4,min_gain=.015,temperature=.30,diagonal=False):
    """Learn a low-rank PSD chart from contrastive covariance and logistic fit.

    Training chooses spectral axes; validation chooses rank and gates promotion.
    Max rank is a compute budget, not the known hidden rank. Diagonal control
    restricts axes to coordinate axes, with identical fitting/gating.
    """
    _compatible(train,cal)
    if type(max_rank) is not int or max_rank<1 or not 0<=min_gain<1 or not np.isfinite(temperature) or temperature<=0:
        raise ValueError("invalid metric fit budget")
    p,n=train.differences()
    s=(n.T@n-p.T@p)/len(train)
    if diagonal:
        order=np.argsort(np.abs(np.diag(s)-np.trace(s)/train.dim))[::-1]
        axes=np.eye(train.dim)[:,order]
    else:
        vals,vecs=np.linalg.eigh(s)
        axes=vecs[:,np.argsort(np.abs(vals-np.mean(vals)))[::-1]]
    base=LowRankMetric.identity(train.dim)
    baseline=metrics(base.preference_margins(cal),temperature)["loss"]
    options=[]
    for r in range(1,min(max_rank,train.dim)+1):
        u=axes[:,:r]
        f=(n@u)**2-(p@u)**2
        offset=np.sum(n*n-p*p,axis=1)
        reg=.001
        lipschitz=float(np.linalg.eigvalsh(f.T@f/len(f))[-1])/(4*temperature**2)+reg
        step=1/max(lipschitz,1e-8); w=np.zeros(r)
        for _ in range(100):
            margin=(offset+f@w)/temperature
            weight=1/(1+np.exp(np.clip(margin,-60,60)))
            grad=-(f.T@weight)/(len(f)*temperature)+reg*w
            w=np.clip(w-step*grad,-.80,8.)
        model=LowRankMetric(u,w)
        loss=metrics(model.preference_margins(cal),temperature)["loss"]
        options.append((loss,r,model))
    best=min(o[0] for o in options)
    # Favor a smaller chart if essentially equal held-out predictive loss.
    loss,r,model=min((o for o in options if o[0]<=best+.002),key=lambda o:o[1])
    gain=1-loss/max(baseline,1e-12)
    acc=metrics(model.preference_margins(cal),temperature)["accuracy"]
    # A model merely flattening random preferences can beat an overconfident
    # Euclidean baseline. Require beating the uninformative predictor too.
    z=1.96; ncal=len(cal)
    lower=(acc+z*z/(2*ncal)-z*np.sqrt(acc*(1-acc)/ncal+z*z/(4*ncal*ncal)))/(1+z*z/ncal)
    supported=(gain>=min_gain and loss<np.log(2)*(1-min_gain) and lower>.50)
    return (model if supported else None),float(gain)


def _groups(cues,radius,budget):
    centers=[]; sums=[]; counts=[]
    # Stable row traversal; no hidden context classification or known K.
    for cue in cues:
        if centers:
            d=np.linalg.norm(np.asarray(centers)-cue,axis=1); j=int(np.argmin(d))
        else:
            d=np.empty(0); j=-1
        if j<0 or d[j]>radius:
            if len(centers)>=budget:
                continue
            centers.append(cue.copy());sums.append(cue.copy());counts.append(1)
        else:
            sums[j]+=cue;counts[j]+=1;centers[j]=sums[j]/counts[j]
    return np.asarray(centers)


def _assignment(cues,centers,radius):
    d=np.linalg.norm(cues[:,None,:]-centers[None,:,:],axis=2)
    a=np.argmin(d,axis=1)
    return np.where(d[np.arange(len(a)),a]<=radius,a,-1)


def calibrate_margin(metric,holdout,target_risk=.08,min_support=30):
    """Empirical error/coverage gate on a separate event partition.

    Adaptive threshold, NOT a formal generalization guarantee. Infinite
    threshold means no confidence-supported choice. Calibration at gain=1.
    """
    m=metric.preference_margins(holdout)
    gaps=np.abs(m)
    for t in np.unique(np.quantile(gaps,np.linspace(0,.95,20))):
        selected=gaps>=max(float(t),1e-10)
        n=int(selected.sum())
        if n>=min_support:
            risk=float(np.mean(m[selected]<=0))
            if risk<=target_risk:
                return max(float(t),1e-10),risk,n
    return float("inf"),None,0


@dataclass(frozen=True)
class Chart:
    chart_id: str
    cue: np.ndarray
    metric: LowRankMetric
    train_support: int
    calibration_support: int
    calibration_gain: float
    revision: int=0
    margin_floor: float=float("inf")
    margin_risk: float|None=None
    margin_support: int=0

    def __post_init__(self):
        c=np.asarray(self.cue,dtype=float)
        if c.ndim!=1 or not len(c) or not np.isfinite(c).all():
            raise ValueError("invalid chart cue")
        object.__setattr__(self,"cue",_frozen(c))


@dataclass(frozen=True)
class Neuromodulation:
    """External bounded gain/budget inputs, NOT simulated native chemistry."""
    accessibility: float=1.
    energy: float=1.

    def __post_init__(self):
        if not (np.isfinite(self.accessibility) and np.isfinite(self.energy)
                and 0<=self.accessibility<=1 and 0<=self.energy<=1):
            raise ValueError("modulation inputs must be in [0,1]")

    @property
    def strength(self):
        return self.accessibility*self.energy


@dataclass(frozen=True)
class MetricView:
    charts: tuple[Chart,...]
    weights: tuple[float,...]
    strength: float
    residual: float
    snapshot: str

    def __post_init__(self):
        if (not self.charts or len(self.charts)!=len(self.weights)
                or any(c.metric.dim!=self.charts[0].metric.dim for c in self.charts)
                or not np.isfinite(self.weights).all() or min(self.weights)<0
                or abs(sum(self.weights)-1)>1e-8 or not 0<=self.strength<=1
                or not np.isfinite(self.residual) or self.residual<0):
            raise ValueError("invalid convex metric view")

    @property
    def dim(self):
        return self.charts[0].metric.dim

    def squared(self,differences):
        a=np.asarray(differences,dtype=float)
        if a.ndim<1 or a.shape[-1]!=self.dim or not np.isfinite(a).all() or (a.size and np.max(np.abs(a))>1e8):
            raise ValueError("invalid view vectors")
        s=np.sum(a*a,axis=-1)
        if self.strength:
            for c,w in zip(self.charts,self.weights):
                if w:
                    s=s+self.strength*w*c.metric.correction(a)
        return np.maximum(s,0.)

    def cosine(self,left,right):
        u,v=np.asarray(left,float),np.asarray(right,float)
        if u.shape!=(self.dim,) or v.shape!=u.shape:
            raise ValueError("vector dimension mismatch")
        uu=float(self.squared(u));vv=float(self.squared(v))
        if min(uu,vv)<=1e-15:
            raise ValueError("zero metric direction")
        uv=.5*(uu+vv-float(self.squared(u-v)))
        return float(np.clip(uv/np.sqrt(uu*vv),-1,1))

    @property
    def confidence_floor(self):
        # Calibrated at full strength only. Interpolation uses a conservative
        # heuristic, not a calibrated probability for an unseen context.
        return max(c.margin_floor for c in self.charts) if self.strength==1. else float("inf")

    def dense(self):
        return np.eye(self.dim)+self.strength*sum(
            w*(c.metric.dense()-np.eye(self.dim)) for c,w in zip(self.charts,self.weights))

    @property
    def active_rank(self):
        return sum(c.metric.rank for c,w in zip(self.charts,self.weights) if w and self.strength)


def _convex_project(cue,centers,max_span):
    """Exact tiny convex hull projection, enumerating <= 2^max_active faces.

    Affine mixtures are hypotheses. No extrapolation beyond the local hull;
    excessive chart span is not treated as an interpolatable neighborhood.
    """
    best=None
    for k in range(1,len(centers)+1):
        for ids in combinations(range(len(centers)),k):
            cs=centers[list(ids)]
            if k>1 and np.max(np.linalg.norm(cs[:,None,:]-cs[None,:,:],axis=2))>max_span:
                continue
            if k==1:
                w=np.ones(1)
            else:
                x=np.linalg.lstsq((cs[1:]-cs[0]).T,cue-cs[0],rcond=None)[0]
                w=np.r_[1-x.sum(),x]
                if w.min() < -1e-9:
                    continue
                w=np.maximum(w,0);w/=w.sum()
            err=float(np.linalg.norm(w@cs-cue))
            if best is None or err<best[0]-1e-10:
                best=(err,ids,w)
    return best


@dataclass(frozen=True)
class ContextAtlas:
    charts: tuple[Chart,...]
    cue_radius: float
    max_span: float
    max_active: int
    max_charts: int
    max_rank: int
    min_train: int
    min_cal: int
    seen_events: frozenset[str]
    lineage: str
    version: int=0
    _snapshot: str=field(init=False,repr=False,compare=False)

    def __post_init__(self):
        if not self.charts or len(self.charts)>self.max_charts:
            raise ValueError("invalid atlas chart population")
        object.__setattr__(self,"_snapshot",self._compute_digest())

    @property
    def dim(self):
        return self.charts[0].metric.dim

    def digest(self):
        return self._snapshot

    def _compute_digest(self):
        h=sha256(repr((self.lineage,self.version,self.cue_radius,self.max_span,self.max_active,
                       self.max_charts,self.max_rank,self.min_train,self.min_cal,sorted(self.seen_events))).encode())
        for c in self.charts:
            h.update(repr((c.chart_id,c.revision,c.train_support,c.calibration_support,c.calibration_gain,c.margin_floor,c.margin_risk,c.margin_support)).encode())
            for a in (c.cue,c.metric.axes,c.metric.delta):
                h.update(repr(a.shape).encode());h.update(a.tobytes())
        return h.hexdigest()

    @staticmethod
    def _learn_charts(train,cal,*,radius,budget,max_rank,min_train,min_cal):
        centers=_groups(train.cues,radius,budget)
        if not len(centers):
            return []
        at=_assignment(train.cues,centers,radius)
        ac=_assignment(cal.cues,centers,radius)
        out=[]
        for j,c in enumerate(centers):
            t=at==j; v=ac==j
            if t.sum()<min_train or v.sum()<min_cal:
                continue
            mt,mv=train.subset(t),cal.subset(v)
            # Deterministically split independent calibration event IDs (not
            # participant rows) into rank validation and confidence-gate sets.
            order=np.argsort(np.asarray(mv.events))
            split=len(order)//2
            metric,gain=fit_metric(mt,mv.subset(order[:split]),max_rank=max_rank)
            if metric is not None:
                floor,risk,support=calibrate_margin(metric,mv.subset(order[split:]))
                out.append((c,metric,len(mt),len(mv),gain,0,floor,risk,support))
        return out

    @classmethod
    def learn(cls,train,cal,*,cue_radius=.18,max_span=2.8,max_active=3,
              max_charts=8,max_rank=4,min_train=80,min_cal=40):
        _compatible(train,cal)
        if (not 0<cue_radius<max_span or not np.isfinite(max_span)
                or type(max_active) is not int or not 1<=max_active<=4
                or type(max_charts) is not int or max_charts<1
                or type(max_rank) is not int or max_rank<1
                or type(min_train) is not int or type(min_cal) is not int or min(min_train,min_cal)<3):
            raise ValueError("invalid atlas budget")
        charts=cls._learn_charts(train,cal,radius=cue_radius,budget=max_charts,max_rank=max_rank,
                                 min_train=min_train,min_cal=min_cal)
        if not charts:
            raise ValueError("no independently supported context chart")
        h=sha256()
        for c,m,*_ in charts:
            h.update(c.tobytes());h.update(m.axes.tobytes());h.update(m.delta.tobytes())
        lineage=h.hexdigest()[:24]
        models=tuple(Chart(f"rf3:{lineage}:{i:03d}",*c) for i,c in enumerate(charts))
        return cls(models,cue_radius,max_span,max_active,max_charts,max_rank,min_train,min_cal,
                   frozenset(train.events)|frozenset(cal.events),lineage)

    def _route(self,cue):
        a=np.asarray(cue,dtype=float)
        centers=np.asarray([c.cue for c in self.charts])
        if a.shape!=(centers.shape[1],) or not np.isfinite(a).all() or np.max(np.abs(a))>1e6:
            raise ValueError("invalid causal context cue")
        order=np.argsort(np.linalg.norm(centers-a,axis=1),kind="stable")[:self.max_active]
        residual,ids,w=_convex_project(a,centers[order],self.max_span)
        if residual>self.cue_radius:
            return None
        keep=w>1e-10
        w=w[keep];w/=w.sum()
        return tuple(self.charts[order[i]] for i in np.asarray(ids)[keep]),tuple(map(float,w)),residual

    def view(self,cue,modulation=Neuromodulation()):
        selection=self._route(cue)
        if selection is None:
            return None
        c,w,r=selection
        return MetricView(c,w,modulation.strength,r,self.digest())

    def pinned(self,chart_id,modulation=Neuromodulation()):
        chart=next((c for c in self.charts if c.chart_id==chart_id),None)
        if chart is None:
            raise KeyError(chart_id)
        return MetricView((chart,),(1.,),modulation.strength,0.,self.digest())

    def _check(self,*batches):
        _compatible(*batches)
        if batches[0].dim!=self.dim or batches[0].cues.shape[1]!=len(self.charts[0].cue):
            raise ValueError("atlas dimension mismatch")

    def extend(self,train,cal):
        """Birth only out-of-atlas cues, independent metric evidence, bounded slots."""
        self._check(train,cal)
        if len(self.charts)>=self.max_charts:
            return self
        t=np.asarray([e not in self.seen_events and self._route(c) is None for e,c in zip(train.events,train.cues)])
        v=np.asarray([e not in self.seen_events and self._route(c) is None for e,c in zip(cal.events,cal.cues)])
        if t.sum()<self.min_train or v.sum()<self.min_cal:
            return self
        charts=self._learn_charts(train.subset(t),cal.subset(v),radius=self.cue_radius,
                                  budget=self.max_charts-len(self.charts),max_rank=self.max_rank,
                                  min_train=self.min_train,min_cal=self.min_cal)
        if not charts:
            return self
        # A centroid may fall back within the existing hull even if sampled
        # rows were outliers; don't promote such aliased contexts.
        charts=[c for c in charts if self._route(c[0]) is None]
        if not charts:
            return self
        new=tuple(Chart(f"rf3:{self.lineage}:{len(self.charts)+j:03d}",*c) for j,c in enumerate(charts))
        return replace(self,charts=self.charts+new,version=self.version+1,
                       seen_events=self.seen_events|frozenset(train.events)|frozenset(cal.events))

    def refine(self,chart_id,train,cal,replay,*,eta=.35,max_delta=2.,min_gain=.003,replay_tolerance=.01):
        """Local candidate update: trust bound + new calibration + protected replay.

        Replay is never used to fit the metric. Rejection returns the same
        immutable atlas. A successful revision still needs native arbitration.
        """
        self._check(train,cal,replay)
        if (not 0<eta<=.5 or not np.isfinite(max_delta) or max_delta<=0
                or not 0<=min_gain<1 or not 0<=replay_tolerance<.1):
            raise ValueError("invalid refinement gates")
        index=next((i for i,c in enumerate(self.charts) if c.chart_id==chart_id),None)
        if index is None:
            raise KeyError(chart_id)
        old=self.charts[index]
        def reject(reason,**details):
            return UpdateDecision(self,False,reason,details)
        if set(train.events+cal.events)&self.seen_events:
            return reject("reused_learning_evidence")
        if (len(train)<self.min_train or len(cal)<self.min_cal or len(replay)<self.min_cal
                or any(np.max(np.linalg.norm(b.cues-old.cue,axis=1))>self.cue_radius
                       for b in (train,cal,replay))):
            return reject("insufficient_local_evidence")
        order=np.argsort(np.asarray(cal.events));split=len(order)//2
        validation=cal.subset(order[:split])
        confidence=cal.subset(order[split:])
        candidate,_=fit_metric(train,validation,max_rank=self.max_rank)
        if candidate is None:
            return reject("no_validated_metric")
        new=LowRankMetric.from_dense((1-eta)*old.metric.dense()+eta*candidate.dense(),self.max_rank)
        delta=float(np.linalg.norm(new.dense()-old.metric.dense(),ord=2))
        if delta>max_delta:
            return reject("trust_region",spectral_delta=delta)
        before=metrics(old.metric.preference_margins(validation));after=metrics(new.preference_margins(validation))
        rb=metrics(old.metric.preference_margins(replay));ra=metrics(new.preference_margins(replay))
        details={"spectral_delta":delta,"cal_before":before,"cal_after":after,
                 "replay_before":rb,"replay_after":ra}
        # Check both accuracy and continuous loss; old evidence remains protected.
        if (ra["accuracy"]+replay_tolerance<rb["accuracy"]
                or ra["loss"]>rb["loss"]+replay_tolerance):
            return reject("protected_replay",**details)
        gain=1-after["loss"]/max(before["loss"],1e-12)
        if gain<min_gain:
            return reject("no_incremental_gain",**details)
        floor,risk,support=calibrate_margin(new,confidence)
        fresh=Chart(old.chart_id,old.cue,new,len(train),len(cal),gain,old.revision+1,floor,risk,support)
        charts=self.charts[:index]+(fresh,)+self.charts[index+1:]
        atlas=replace(self,charts=charts,version=self.version+1,
                      seen_events=self.seen_events|frozenset(train.events)|frozenset(cal.events))
        return UpdateDecision(atlas,True,"committed_shadow_revision",details)


@dataclass(frozen=True)
class UpdateDecision:
    atlas: ContextAtlas
    committed: bool
    reason: str
    details: dict


@dataclass(frozen=True)
class Neighbor:
    identity: str
    squared_distance: float
    snapshot: str
    query: str
    cue: tuple[float,...]
    chart_weights: tuple[tuple[str,int,float],...]
    modulation_strength: float
    cue_residual: float
    evidence: str="geometric_candidate"


def rank_anchors(index: RelationalFiberConnectome,atlas: ContextAtlas,cue,query,candidates,
                 *,top_k=8,modulation=Neuromodulation(),require_margin=False):
    if type(top_k) is not int or top_k<1 or index.dim!=atlas.dim:
        raise ValueError("invalid retrieval budget or coordinate space")
    view=atlas.view(cue,modulation)
    if view is None:
        return ()
    ids=tuple(sorted(set(candidates)))
    if not ids:
        return ()
    a=np.asarray([index.anchor(i) for i in ids],dtype=float)-index.anchor(query)
    distances=view.squared(a)
    order=sorted(range(len(ids)),key=lambda i:(distances[i],ids[i]))
    if require_margin and (len(order)<2 or distances[order[1]]-distances[order[0]]<view.confidence_floor):
        return ()
    receipt=tuple((c.chart_id,c.revision,w) for c,w in zip(view.charts,view.weights))
    return tuple(Neighbor(ids[i],float(distances[i]),view.snapshot,query,tuple(map(float,cue)),
                          receipt,view.strength,view.residual) for i in order[:top_k])


def contextual_fiber_kernel(index: RelationalFiberConnectome,bank: RoleBank,
                            anchor_view: MetricView,left,right,role_view: MetricView|None=None):
    """Factorized context cosine over anchor × role coordinates; no dense tensor."""
    if set(index.roles)!=set(bank.role_ids) or index.dim!=anchor_view.dim:
        raise ValueError("incompatible role/index/metric snapshot")
    centers={p.role_id:p.center for p in bank.prototypes}
    r,i=left;s,j=right
    a,b=centers[r],centers[s]
    role=float(np.clip(a@b,-1,1)) if role_view is None else role_view.cosine(a,b)
    return anchor_view.cosine(index.anchor(i),index.anchor(j))*role
