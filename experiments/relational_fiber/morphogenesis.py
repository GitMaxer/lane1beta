"""RFC14: bounded, evidence-gated morphogenesis of sparse predictive wiring.

Anchors are never moved. A primitive is a quantized role-pair dot; a motif
is a product of two incident primitives or three sides of a role triangle.
Only prior-world failures authorize dense probing, before outcomes arrive.
Independent fit/selection/calibration worlds authorize immutable births.
"""
from dataclasses import dataclass, replace
from hashlib import sha256
from itertools import combinations
import json
import math
import numpy as np

from emergent_roles import _frozen
from semantic_atlas import PairSchema, RoleBinding, _id, _json, _unique, _stats, _ridge, MAX_RECORDS, MAX_TARGETS
from atlas_adaptation import MAX_EXPERTS, MAX_EVENTS, MAX_WORLDS, MAX_CHECKPOINT_BYTES

MAX_FEATURES = 12
MAX_PRIMITIVES = 24
MAX_MOTIFS = 1024
MAX_GROUP = 16
TRAIN, SELECT, CAL = 4, 3, 3
BLOCK = TRAIN + SELECT + CAL
MAX_PROBE_ROWS = 128

def _frozen_codes(x):
    a=np.ascontiguousarray(x,dtype=np.int16)
    return np.frombuffer(a.tobytes(),dtype=np.int16).reshape(a.shape)
MARGIN = .10
REG = .01


@dataclass(frozen=True)
class GroupBinding:
    """Explicit, unordered role fillers; no role induction or identity merging.
    Each entity belongs to at most one role in this binding.
    """
    event: str
    world: str
    schema: tuple
    groups: tuple

    def __post_init__(self):
        if (not _id(self.event) or not _id(self.world) or type(self.schema) is not tuple
                or not 2 <= len(self.schema) <= 32 or len(set(self.schema)) != len(self.schema)
                or not all(_id(x) for x in self.schema) or type(self.groups) is not tuple
                or len(self.groups) != len(self.schema)
                or any(type(g) is not tuple or not 1 <= len(g) <= MAX_GROUP
                       or not all(_id(x) for x in g) or tuple(sorted(g)) != g for g in self.groups)):
            raise ValueError("invalid group binding")
        flat = tuple(x for g in self.groups for x in g)
        if len(set(flat)) != len(flat):
            raise ValueError("duplicate group occupancy")


def pair_codes(schema, store, binding, indices):
    """Mean cross-filler cosine, without normalizing away group dispersion.
    Each singleton is exactly the original pair code. The centroid is a
    temporary view; neither identities nor canonical anchors are replaced.
    """
    if isinstance(binding, RoleBinding):
        return schema._encode_indices(store, binding, indices)
    if not isinstance(binding, GroupBinding) or binding.world != store.world or binding.schema != schema.roles:
        raise ValueError("invalid group scope")
    if any(x not in store.lookup for g in binding.groups for x in g):
        raise ValueError("unknown group anchor")
    z = np.asarray([store.vectors[[store.lookup[x] for x in g]].mean(axis=0) for g in binding.groups])
    v = np.einsum("ij,ij->i", z[indices[:,0]], z[indices[:,1]])
    return tuple(int(q) for q in np.floor(np.clip(v,-1.,1.)/schema.step+.5+1e-10))


def primitives(features):
    return tuple(sorted({p for f in features for p in f}))


def validate_features(schema, features):
    if (type(features) is not tuple or not 1 <= len(features) <= MAX_FEATURES
            or len(set(features)) != len(features) or tuple(sorted(features)) != features
            or len(primitives(features)) > MAX_PRIMITIVES):
        raise ValueError("invalid sparse wiring budget")
    for f in features:
        if (type(f) is not tuple or not 1 <= len(f) <= 3 or tuple(sorted(set(f))) != f
                or any(type(i) is not int or not 0 <= i < schema.count for i in f)):
            raise ValueError("invalid feature")
        edges = [set(schema.pairs[i]) for i in f]
        if len(f) == 2 and not edges[0] & edges[1]:
            raise ValueError("nonincident motif")
        if len(f) == 3 and len(set.union(*edges)) != 3:
            raise ValueError("nontriangle motif")


def motif_catalog(schema, budget=MAX_MOTIFS):
    """Deterministic bounded sample, independent of targets. For small
    schemas enumerate all wedges and triangles; at scale sample by hash
    across degrees, not by truth labels or observed evaluation outcomes.
    Enumeration O(R^3), retained bank O(budget), never all P^2 products.
    """
    if type(budget) is not int or not 0 <= budget <= MAX_MOTIFS:
        raise ValueError("invalid motif budget")
    ix = {p:i for i,p in enumerate(schema.pairs)}
    wedges, triangles = [], []
    for a,b,c in combinations(range(len(schema.roles)),3):
        p,q,r = ix[a,b],ix[a,c],ix[b,c]
        wedges.extend(((p,q),(p,r),(q,r)))
        triangles.append((p,q,r))
    # p<q<r for the canonical lexicographic PairSchema.
    def key(f): return sha256(_json([schema.digest,f])).digest()
    nc = min(len(triangles), budget//4)
    nw = min(len(wedges), budget-nc)
    nc = min(len(triangles), budget-nw)
    return tuple(sorted(sorted(wedges,key=key)[:nw]+sorted(triangles,key=key)[:nc]))


def design(q, cols, features, step):
    """Evaluate every unique monomial only once per row."""
    pos = {p:i for i,p in enumerate(cols)}
    raw = q * step
    return np.column_stack([np.prod(raw[:,[pos[i] for i in f]],axis=1) for f in features])


@dataclass(frozen=True)
class Wiring:
    schema: PairSchema
    role_snapshot: str
    features: tuple
    center: np.ndarray
    scale: np.ndarray
    target: np.ndarray
    weights: np.ndarray
    cal_loss: float
    cal_null: float
    parent: str | None = None

    def __post_init__(self):
        validate_features(self.schema,self.features)
        k = len(self.features)
        if (not _id(self.role_snapshot) or self.center.shape != (k,) or self.scale.shape != (k,)
                or self.target.ndim != 1 or not 1 <= len(self.target) <= MAX_TARGETS
                or self.weights.shape != (k,len(self.target)) or np.any(self.scale <= 0)
                or not all(np.isfinite(a).all() for a in (self.center,self.scale,self.target,self.weights))
                or not all(math.isfinite(v) and v >= 0 for v in (self.cal_loss,self.cal_null))
                or (self.parent is not None and (not _id(self.parent) or len(self.parent)!=64))):
            raise ValueError("invalid wiring parameters")
        for name in ("center","scale","target","weights"):
            object.__setattr__(self,name,_frozen(getattr(self,name)))

    @classmethod
    def from_atlas(cls,model):
        if not model.promoted: raise ValueError("initial atlas not calibrated")
        order = sorted(range(len(model.facets)),key=lambda i:model.facets[i])
        # Algebraic conversion; roundoff only from multiplication order.
        # RFC13 calibration loss is target-standardized; max target
        # variance gives a conservative upper bound on raw MSE.
        return cls(model.schema,model.role_snapshot,tuple((model.facets[i],) for i in order),
                   model.center[order],model.scale[order],model.target_center,
                   model.weights[order]*model.target_scale,model.calibration_loss*float(np.max(model.target_scale**2)),
                   model.null_loss*float(np.max(model.target_scale**2)))

    def predict_design(self,x):
        return (x-self.center)/self.scale@self.weights+self.target

    def payload(self):
        return dict(features=self.features,center=self.center.tolist(),scale=self.scale.tolist(),
                    target=self.target.tolist(),weights=self.weights.tolist(),cal_loss=self.cal_loss,
                    cal_null=self.cal_null,parent=self.parent)

    @property
    def digest(self):
        return sha256(_json([self.schema.digest,self.role_snapshot,self.payload()])).hexdigest()


@dataclass(frozen=True)
class Ticket:
    world: str
    store_digest: str
    events: tuple
    active: int | None
    snapshots: tuple
    predictions: tuple
    probe_cols: tuple
    probe_codes: np.ndarray
    pair_products: int
    motif_products: int
    scope: tuple

    @property
    def prediction(self):
        return None if self.active is None else self.predictions[self.active]


@dataclass(frozen=True)
class Evidence:
    world: str
    store_digest: str
    events: tuple
    cols: tuple
    codes: np.ndarray
    future: np.ndarray


def _loss(y,p,w):
    return float(w@np.mean((y-p)**2,axis=1))


def _partition(rows,features,step):
    q = np.vstack([r.codes for r in rows])
    y = np.vstack([r.future for r in rows])
    w = np.concatenate([np.full(len(r.events),1/(len(rows)*len(r.events))) for r in rows])
    return design(q,rows[0].cols,features,step),y,w


def _cost(features):
    return len(features)+.25*len(primitives(features))


class Morphogenesis:
    """Bounded immutable lineage, sparse shadow union, causal novelty probes.
    Fixed mode is the paired ablation: same detection/selection/calibration,
    same capacity, but refits only previously instantiated topologies.
    """
    def __init__(self,initial,*,allow_growth=True,motif_budget=MAX_MOTIFS):
        if type(allow_growth) is not bool or not isinstance(initial,Wiring) or initial.parent is not None:
            raise ValueError("invalid initial lineage")
        self.models=(initial,);self.allow_growth=allow_growth;self.motif_budget=motif_budget
        self.catalog=motif_catalog(initial.schema,motif_budget) if allow_growth else ()
        if type(motif_budget) is not int or not 0<=motif_budget<=MAX_MOTIFS:raise ValueError("motif budget")
        self.active=0;self.suspended=False;self.votes=[];self.last_failed=False
        self.worlds=set();self.events=set();self.buffer=[];self.proposals=0;self.pending=None
        self.birth_receipts=()
        self._compile()

    def _compile(self):
        self.features=tuple(sorted({f for m in self.models for f in m.features}))
        self.cols=primitives(self.features)
        pos={f:i for i,f in enumerate(self.features)}
        self.model_cols=tuple(tuple(pos[f] for f in m.features) for m in self.models)
        self.indices=self.models[0].schema.indices(self.cols)
        self.omitted=tuple(i for i in range(self.models[0].schema.count) if i not in self.cols)
        self.omitted_ix=self.models[0].schema.indices(self.omitted)

    def issue(self,store,bindings):
        bindings=tuple(bindings);events=tuple(b.event for b in bindings)
        if (self.pending is not None or store.world in self.worlds or len(self.worlds)>=MAX_WORLDS
                or not 1<=len(events)<=MAX_RECORDS or len(set(events))!=len(events)
                or set(events)&self.events or len(self.events)+len(events)>MAX_EVENTS):
            raise ValueError("fresh nonempty world required")
        s=self.models[0].schema
        q=np.asarray([pair_codes(s,store,b,self.indices) for b in bindings],dtype=np.int16)
        x=design(q,self.cols,self.features,s.step)
        predictions=tuple(_frozen(m.predict_design(x[:,ix])) for m,ix in zip(self.models,self.model_cols))
        if not all(np.isfinite(p).all() for p in predictions):raise ValueError("nonfinite prediction")
        # No probe triggered by current outcomes; extra pair products only
        # on bounded prefix after previous closed-world all-expert failure.
        pc=();pq=np.empty((0,0),dtype=np.int16);extra=0
        if self.last_failed and len(self.models)<MAX_EXPERTS:
            n=min(MAX_PROBE_ROWS,len(events))
            if self.allow_growth:
                pc=tuple(range(s.count));pq=np.empty((n,s.count),dtype=np.int16)
                pq[:,self.cols]=q[:n]
                if self.omitted:
                    pq[:,self.omitted]=[pair_codes(s,store,b,self.omitted_ix) for b in bindings[:n]]
                extra=n*len(self.omitted)
            else:
                pc=self.cols;pq=q[:n]
        t=Ticket(store.world,store.digest,events,None if self.suspended else self.active,
                 tuple(m.digest for m in self.models),predictions,pc,_frozen_codes(pq),
                 len(events)*len(self.cols)+extra,
                 len(events)*sum(len(f)-1 for f in self.features),self.cols)
        self.pending=t
        return t

    def observe(self,ticket,outcomes):
        if ticket is not self.pending or set(outcomes)!=set(ticket.events):
            raise ValueError("unmatched future receipt")
        y=np.asarray([outcomes[e] for e in ticket.events],dtype=float)
        if y.shape!=ticket.predictions[0].shape or not np.isfinite(y).all():raise ValueError("invalid future")
        losses=tuple(float(np.mean((p-y)**2)) for p in ticket.predictions)
        nulls=tuple(float(np.mean((m.target-y)**2)) for m in self.models)
        if not all(math.isfinite(v) for v in losses+nulls):raise ValueError("overflowed loss")
        # Calibration scale plus null-relative criterion: a partial
        # topology shift can trigger even if old weights beat a null.
        good=[i for i,(l,n,m) in enumerate(zip(losses,nulls,self.models))
              if l<=max(4*m.cal_loss,.20*n,1e-12)]
        best=min(good,key=lambda i:(losses[i],i)) if good else None
        failed=best is None;self.last_failed=failed
        self.votes=(self.votes+[best])[-2:]
        if len(self.votes)==2 and self.votes[0]==self.votes[1]:
            if best is None:self.suspended=True
            else:self.active=best;self.suspended=False
        self.worlds.add(ticket.world);self.events.update(ticket.events);self.pending=None
        proposal=None
        if not failed or len(self.models)>=MAX_EXPERTS:
            self.buffer.clear()
        elif ticket.probe_cols:
            n=len(ticket.probe_codes)
            self.buffer.append(Evidence(ticket.world,ticket.store_digest,ticket.events[:n],ticket.probe_cols,
                                        ticket.probe_codes,_frozen(y[:n])))
            if len(self.buffer)==BLOCK:
                candidate,proposal=self._propose()
                self.proposals+=1;self.buffer.clear()
                if candidate is not None:
                    self.models+=(candidate,);self.birth_receipts+=(_json(proposal),);self.votes=[];self._compile()
                    # New expert independently calibrated on closed past
                    # worlds. Active only from NEXT issue.
                    self.active=len(self.models)-1;self.suspended=False;self.last_failed=False
        return dict(world=ticket.world,issued=ticket.active,losses=losses,nulls=nulls,failed=failed,
                    next=None if self.suspended else self.active,experts=len(self.models),proposal=proposal,
                    pair_products=ticket.pair_products,motif_products=ticket.motif_products,
                    union_primitives=len(ticket.scope),probe_rows=len(ticket.probe_codes),buffer=len(self.buffer))

    def _propose(self):
        rows=self.buffer
        if len({r.world for r in rows})!=BLOCK or any(r.cols!=rows[0].cols for r in rows):
            raise RuntimeError("invalid evidence block")
        tr,sv,ca=rows[:TRAIN],rows[TRAIN:TRAIN+SELECT],rows[-CAL:]
        old_features=tuple(sorted({f for m in self.models for f in m.features}))
        bank=tuple(sorted(set(old_features)|({(i,) for i in rows[0].cols}|set(self.catalog) if self.allow_growth else set())))
        x,y,w=_partition(tr,bank,self.models[0].schema.step)
        v,z,u=_partition(sv,bank,self.models[0].schema.step)
        xm,xs=_stats(x,w);a=(x-xm)/xs;b=y-w@y;target=w@y
        vv=(v-xm)/xs;pos={f:i for i,f in enumerate(bank)}
        null_s=_loss(z,target,u)
        def fit(cols):
            cols=tuple(sorted(cols));features=tuple(bank[i] for i in cols)
            coef=_ridge(a,b,w,cols,REG)
            m=Wiring(self.models[0].schema,self.models[0].role_snapshot,features,xm[list(cols)],xs[list(cols)],
                     target,coef,0.,0.,self.models[0].digest)
            return m,_loss(z,vv[:,cols]@coef+target,u)
        def objective(item):
            m,l=item
            return l+.002*null_s*_cost(m.features),_cost(m.features),m.features
        fixed=min((fit(tuple(pos[f] for f in m.features)) for m in self.models),key=objective)
        candidates=[fixed];path=[];res=b.copy();chosen=[]
        if self.allow_growth:
            # Standardized residual pursuit. A true pure product can be
            # discovered even if its primitive marginal correlations are 0.
            for _ in range(MAX_FEATURES):
                scores=np.sum((a.T@(w[:,None]*res))**2,axis=1)
                if chosen:scores[chosen]=-np.inf
                pick=None
                for i in np.argsort(-scores,kind="stable"):
                    if not np.isfinite(scores[i]):break
                    f=tuple(sorted(bank[j] for j in chosen+[int(i)]))
                    if len(primitives(f))<=MAX_PRIMITIVES:
                        pick=int(i);break
                if pick is None:break
                chosen.append(pick);m,l=fit(chosen);candidates.append((m,l))
                path.append([len(chosen),l])
                cols=tuple(pos[f] for f in m.features)
                res=b-a[:,cols]@m.weights
        selected,selection_loss=min(candidates,key=objective)
        fixed_model,fixed_selection=fixed
        # Selection freezes the sole candidate. Calibration is never used
        # to pick another model or retry the same block.
        cal_bank=tuple(sorted(set(old_features)|set(selected.features)|set(fixed_model.features)))
        c,t,h=_partition(ca,cal_bank,self.models[0].schema.step)
        cal_pos={f:i for i,f in enumerate(cal_bank)}
        def score(m):
            p=m.predict_design(c[:,[cal_pos[f] for f in m.features]])
            return _loss(t,p,h),p
        old=min((score(m)[0],i) for i,m in enumerate(self.models))
        old_loss=old[0];fixed_loss,_=score(fixed_model);new,pred=score(selected)
        null=_loss(t,target,h)
        structural=all(selected.features!=m.features for m in self.models)
        parent=min(self.models,key=lambda m:(score(m)[0],m.digest))
        pruned=set(selected.features)<set(fixed_model.features)
        # Promote a new topology only with independent additional value or
        # strict pruning with quantified noninferiority. All calibration
        # worlds must separately beat the fit-only null.
        structural_ok=(not structural or new<(1-MARGIN)*fixed_loss or
                       (pruned and new<=fixed_loss+.005*null))
        offset=0;per_world=[]
        for r in ca:
            n=len(r.events);v=t[offset:offset+n];p=pred[offset:offset+n];offset+=n
            per_world.append([float(np.mean((v-p)**2)),float(np.mean((v-target)**2))])
        accepted=bool(new<(1-MARGIN)*min(old_loss,null) and structural_ok and
                      all(l<(1-MARGIN)*n for l,n in per_world))
        selected=replace(selected,parent=parent.digest,cal_loss=new,cal_null=null)
        removed=tuple(sorted(set(parent.features)-set(selected.features)))
        born=tuple(sorted(set(selected.features)-set(parent.features)))
        # Commit to the discarded evidence without retaining dense geometry.
        # This is provenance/integrity, not authenticity or a causal proof.
        evidence_hashes=[sha256(_json([r.world,r.store_digest,r.events,r.cols,
                                      r.codes.tolist(),r.future.tolist()])).hexdigest() for r in rows]
        record=dict(accepted=accepted,structural=structural,pruned=pruned,parent=parent.digest,
                    evidence_sha256=evidence_hashes,
                    candidate=selected.digest,features=selected.features,added=born,removed=removed,
                    new_motifs=tuple(f for f in born if len(f)>1),selection_loss=selection_loss,
                    fixed_selection=fixed_selection,calibration_loss=new,fixed_calibration_loss=fixed_loss,
                    old_loss=old_loss,null_loss=null,per_world=per_world,fit_worlds=[r.world for r in tr],
                    select_worlds=[r.world for r in sv],cal_worlds=[r.world for r in ca],
                    candidates=len(bank),path=path,probe_events=sum(len(r.events) for r in rows),
                    archived_experts=len(self.models),
                    search_feature_rows=(len(x)+len(v))*len(bank),
                    calibration_feature_rows=len(c)*len(cal_bank),
                    residual_scores=len(path)*len(bank),
                    probe_payload_bytes=sum(r.codes.nbytes+r.future.nbytes for r in rows))
        return (selected if accepted else None),record

    def checkpoint(self):
        if self.pending is not None:raise ValueError("cannot checkpoint a live ticket")
        s=self.models[0].schema
        p=dict(version=1,roles=s.roles,step=s.step,role_snapshot=self.models[0].role_snapshot,
               models=[m.payload() for m in self.models],birth_receipts=[json.loads(r) for r in self.birth_receipts],
               allow_growth=self.allow_growth,motif_budget=self.motif_budget,
               active=self.active,suspended=self.suspended,votes=self.votes,last_failed=self.last_failed,
               worlds=sorted(self.worlds),events=sorted(self.events),proposals=self.proposals,
               buffer=[dict(world=r.world,store_digest=r.store_digest,events=r.events,cols=r.cols,
                            codes=r.codes.tolist(),future=r.future.tolist()) for r in self.buffer])
        digest=sha256(_json(p)).hexdigest();blob=_json(dict(payload=p,sha256=digest))
        if len(blob)>MAX_CHECKPOINT_BYTES:raise ValueError("morphogenesis checkpoint budget")
        return blob,digest


def restore(blob,*,expected_digest,role_snapshot):
    if type(blob) is not bytes or len(blob)>MAX_CHECKPOINT_BYTES:raise ValueError("checkpoint budget")
    env=json.loads(blob,object_pairs_hook=_unique,parse_constant=lambda v:(_ for _ in ()).throw(ValueError(v)))
    if type(env) is not dict or set(env)!={"payload","sha256"}:raise ValueError("checkpoint envelope")
    p=env["payload"];digest=sha256(_json(p)).hexdigest()
    keys={"version","roles","step","role_snapshot","models","birth_receipts","allow_growth","motif_budget",
          "active","suspended","votes","last_failed","worlds","events","proposals","buffer"}
    if (type(p) is not dict or set(p)!=keys or digest!=expected_digest or digest!=env["sha256"] or p["role_snapshot"]!=role_snapshot
            or type(p["version"]) is not int or p["version"]!=1 or type(p["models"]) is not list
            or not 1<=len(p["models"])<=MAX_EXPERTS):
        raise ValueError("checkpoint scope")
    s=PairSchema(tuple(p["roles"]),p["step"])
    def model(v):
        if type(v) is not dict or set(v)!={"features","center","scale","target","weights","cal_loss","cal_null","parent"}:
            raise ValueError("invalid wiring payload")
        return Wiring(s,role_snapshot,tuple(tuple(f) for f in v["features"]),
                      *(np.asarray(v[k],dtype=float) for k in ("center","scale","target","weights")),
                      v["cal_loss"],v["cal_null"],v["parent"])
    models=tuple(model(v) for v in p["models"])
    m=Morphogenesis(models[0],allow_growth=p["allow_growth"],motif_budget=p["motif_budget"])
    seen={models[0].digest}
    for v in models[1:]:
        if v.parent not in seen or v.digest in seen or len(v.target)!=len(models[0].target):raise ValueError("invalid lineage")
        if m.allow_growth and any(len(f)>1 and f not in m.catalog and f not in models[0].features for f in v.features):
            raise ValueError("motif outside declared catalog")
        if not m.allow_growth and v.features!=models[0].features:raise ValueError("fixed topology changed")
        seen.add(v.digest)
    m.models=models;m._compile()
    def ids(values,maximum):
        if type(values) is not list or len(values)>maximum or not all(_id(x) for x in values) or len(set(values))!=len(values):
            raise ValueError("invalid replay guard")
        return set(values)
    m.worlds=ids(p["worlds"],MAX_WORLDS);m.events=ids(p["events"],MAX_EVENTS)
    if (len(m.events)<len(m.worlds) or type(p["active"]) is not int or not 0<=p["active"]<len(models)
            or type(p["suspended"]) is not bool or type(p["last_failed"]) is not bool
            or type(p["votes"]) is not list or len(p["votes"])>min(2,len(m.worlds))
            or any(v is not None and (type(v) is not int or not 0<=v<len(models)) for v in p["votes"])
            or type(p["proposals"]) is not int or not len(models)-1<=p["proposals"]<=len(m.worlds)//BLOCK
            or type(p["buffer"]) is not list or len(p["buffer"])>=BLOCK):
        raise ValueError("invalid state")
    m.active=p["active"];m.suspended=p["suspended"];m.votes=p["votes"];m.last_failed=p["last_failed"];m.proposals=p["proposals"]
    if p["buffer"] and (not m.last_failed or len(models)>=MAX_EXPERTS):raise ValueError("invalid probe state")
    # Each permanent child has one frozen acceptance receipt and distinct
    # closed-world partitions. Raw evidence is deliberately not retained.
    receipts=p["birth_receipts"]
    if type(receipts) is not list or len(receipts)!=len(models)-1:raise ValueError("invalid birth receipts")
    certified_worlds=set()
    def hex_digest(x):
        return type(x) is str and len(x)==64 and all(c in "0123456789abcdef" for c in x)
    for child,r in zip(models[1:],receipts):
        if (type(r) is not dict or r.get("accepted") is not True or r.get("candidate")!=child.digest
                or r.get("parent")!=child.parent or r.get("features")!=[list(f) for f in child.features]
                or r.get("calibration_loss")!=child.cal_loss or r.get("null_loss")!=child.cal_null):
            raise ValueError("invalid birth lineage receipt")
        groups=[r.get(k) for k in ("fit_worlds","select_worlds","cal_worlds")]
        if any(type(g) is not list or len(g)!=n or not all(_id(w) for w in g)
               for g,n in zip(groups,(TRAIN,SELECT,CAL))):
            raise ValueError("invalid birth partitions")
        all_worlds=[w for g in groups for w in g]
        hashes=r.get("evidence_sha256")
        if (len(set(all_worlds))!=BLOCK or not set(all_worlds)<=m.worlds or set(all_worlds)&certified_worlds
                or type(hashes) is not list or len(hashes)!=BLOCK or not all(hex_digest(h) for h in hashes)):
            raise ValueError("invalid birth provenance")
        old=r.get("old_loss");fixed=r.get("fixed_calibration_loss")
        per=r.get("per_world")
        if (not all(type(v) in (float,int) and math.isfinite(v) and v>=0 for v in (old,fixed))
                or child.cal_loss>=(1-MARGIN)*min(old,child.cal_null)
                or type(r.get("structural")) is not bool or type(r.get("pruned")) is not bool
                or (r["structural"] and not (child.cal_loss<(1-MARGIN)*fixed or
                    (r["pruned"] and child.cal_loss<=fixed+.005*child.cal_null)))
                or type(per) is not list or len(per)!=CAL or any(type(v) is not list or len(v)!=2
                    or not all(type(a) in (int,float) and math.isfinite(a) and a>=0 for a in v)
                    or v[0]>=(1-MARGIN)*v[1] for v in per)):
            raise ValueError("invalid calibration receipt")
        certified_worlds.update(all_worlds)
    m.birth_receipts=tuple(_json(r) for r in receipts)
    used=set();worlds=set()
    expected_cols=tuple(range(s.count)) if m.allow_growth else m.cols
    for v in p["buffer"]:
        if type(v) is not dict or set(v)!={"world","store_digest","events","cols","codes","future"}:
            raise ValueError("invalid probe payload")
        ev=tuple(v["events"]);cols=tuple(v["cols"]);q=np.asarray(v["codes"],dtype=float);y=np.asarray(v["future"],dtype=float)
        if (v["world"] not in m.worlds or v["world"] in worlds or v["world"] in certified_worlds or not _id(v["store_digest"])
                or not 1<=len(ev)<=MAX_PROBE_ROWS or len(set(ev))!=len(ev) or not set(ev)<=m.events or set(ev)&used
                or cols!=expected_cols or q.shape!=(len(ev),len(cols)) or y.shape!=(len(ev),len(models[0].target))
                or not np.isfinite(q).all() or not np.isfinite(y).all() or np.any(q!=np.floor(q))
                or np.any(np.abs(q*s.step)>1+s.step/2+1e-9)):
            raise ValueError("invalid probe evidence")
        worlds.add(v["world"]);used.update(ev)
        m.buffer.append(Evidence(v["world"],v["store_digest"],ev,cols,_frozen_codes(q),_frozen(y)))
    if m.checkpoint()!=(blob,digest):raise ValueError("noncanonical checkpoint")
    return m
