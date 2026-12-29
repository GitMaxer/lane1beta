"""RFC13: predictive sparse facets over inferred ordered role bindings.

Past-only role inference, world-balanced predictive selection, independent
selection/calibration worlds, and reversible *quantized* addresses from
immutable anchor references. No semantic labels or true pair relevance enter
the learner. Compact keys are candidate indices, never semantic equality.
"""
from collections import defaultdict
from dataclasses import dataclass, field
from hashlib import sha256
from itertools import combinations
from types import MappingProxyType
import json
import math
import numpy as np
from emergent_roles import _frozen

MAX_ROLES=32
MAX_PAIRS=MAX_ROLES*(MAX_ROLES-1)//2
MAX_RECORDS=8192
MAX_ENTITIES=65536
MAX_DIM=4096
MAX_TARGETS=32
MAX_CANDIDATES=256
MAX_BYTES=16*1024*1024


def _id(x):
    return type(x) is str and 0<len(x)<=512


def _unit(a):
    x=np.asarray(a,dtype=float)
    if x.ndim!=2 or not (1<=x.shape[0]<=MAX_ENTITIES and 1<=x.shape[1]<=MAX_DIM) or not np.isfinite(x).all():
        raise ValueError("invalid anchor matrix")
    n=np.linalg.norm(x,axis=1,keepdims=True)
    if not np.isfinite(n).all() or np.any(n<=1e-12):raise ValueError("degenerate anchor")
    return x/n


def _json(x):
    return json.dumps(x,ensure_ascii=True,allow_nan=False,sort_keys=True,separators=(",",":")).encode("ascii")


def _unique(pairs):
    out={}
    for k,v in pairs:
        if k in out:raise ValueError("duplicate key")
        out[k]=v
    return out


@dataclass(frozen=True)
class RoleBinding:
    event:str
    world:str
    schema:tuple[str,...]
    anchors:tuple[str,...]

    def __post_init__(self):
        if (type(self.schema) is not tuple or type(self.anchors) is not tuple
                or not _id(self.event) or not _id(self.world) or not 2<=len(self.schema)<=MAX_ROLES
                or len(self.schema)!=len(self.anchors) or len(set(self.schema))!=len(self.schema)
                or len(set(self.anchors))!=len(self.anchors)
                or not all(_id(x) for x in self.schema+self.anchors)):
            raise ValueError("invalid complete role binding")


@dataclass(frozen=True)
class BindingResult:
    binding:RoleBinding|None
    reason:str


def infer_binding(bank,world,event,window):
    """RFC02 predicts opaque role IDs from the prefix only.
    Reject incomplete/ambiguous/multifill bindings rather than silently
    assigning the remaining role by position or forcing a bijection.
    """
    schema=tuple(sorted(bank.role_ids))
    if not 2<=len(schema)<=MAX_ROLES:return BindingResult(None,"role_budget")
    preds=bank.predict(window.features())
    if len(preds)!=len(schema):return BindingResult(None,"incomplete")
    by={}
    for entity,p in zip(window.participants,preds):
        if p.role_id is None:return BindingResult(None,"unsupported_role")
        if p.role_id in by:return BindingResult(None,"duplicate_role")
        by[p.role_id]=entity
    if set(by)!=set(schema):return BindingResult(None,"incomplete")
    return BindingResult(RoleBinding(event,world,schema,tuple(by[r] for r in schema)),"bound")


@dataclass(frozen=True,init=False,eq=False)
class AnchorStore:
    """Immutable shared canonical anchors, normalized once. Bindings contain
    only references. A world namespace prevents cross-world ID substitution.
    """
    world:str
    ids:tuple
    vectors:np.ndarray
    lookup:object
    digest:str

    def __init__(self,world,anchors):
        if not _id(world) or not 1<=len(anchors)<=MAX_ENTITIES or not all(_id(x) for x in anchors):
            raise ValueError("invalid anchor scope")
        object.__setattr__(self,"world",world)
        names=tuple(sorted(anchors))
        object.__setattr__(self,"ids",names)
        object.__setattr__(self,"vectors",_frozen(_unit(np.asarray([anchors[k] for k in names],dtype=float))))
        object.__setattr__(self,"lookup",MappingProxyType({k:i for i,k in enumerate(names)}))
        h=sha256(_json([world,names,self.vectors.shape]));h.update(self.vectors.tobytes())
        object.__setattr__(self,"digest",h.hexdigest())

    def indices(self,binding,schema):
        if binding.world!=self.world or binding.schema!=schema or any(x not in self.lookup for x in binding.anchors):
            raise ValueError("unbound anchor or schema")
        return np.fromiter((self.lookup[x] for x in binding.anchors),dtype=np.int64)


@dataclass(frozen=True)
class PairSchema:
    roles:tuple[str,...]
    step:float=.025
    _pairs:tuple=field(init=False,repr=False,compare=False)
    _all_ix:np.ndarray=field(init=False,repr=False,compare=False)

    def __post_init__(self):
        if (type(self.roles) is not tuple or not 2<=len(self.roles)<=MAX_ROLES or len(set(self.roles))!=len(self.roles)
                or not all(_id(x) for x in self.roles)
                or not math.isfinite(self.step) or not 1/30000<=self.step<=1.):
            raise ValueError("invalid pair schema")
        object.__setattr__(self,"_pairs",tuple(combinations(range(len(self.roles)),2)))
        object.__setattr__(self,"_all_ix",self.indices(tuple(range(self.count))))

    @property
    def pairs(self):return self._pairs

    @property
    def count(self):return len(self.roles)*(len(self.roles)-1)//2

    @property
    def digest(self):return sha256(_json([self.roles,self.step])).hexdigest()

    def indices(self,facets):
        facets=tuple(facets)
        if (len(set(facets))!=len(facets) or any(type(i) is not int or not 0<=i<self.count for i in facets)):
            raise ValueError("invalid facet index")
        a=np.asarray([self.pairs[i] for i in facets],dtype=np.int64).reshape(-1,2)
        return np.frombuffer(a.tobytes(),dtype=np.int64).reshape(-1,2)

    def encode(self,store,binding,facets=None):
        """Only selected dot products; full schema is not computed implicitly."""
        ix=self._all_ix if facets is None else self.indices(tuple(facets))
        return self._encode_indices(store,binding,ix)

    def _encode_indices(self,store,binding,ix):
        # Precompiled immutable role-pair plan reused by every query.
        rows=store.indices(binding,self.roles);d=store.vectors
        v=np.einsum("ij,ij->i",d[rows[ix[:,0]]],d[rows[ix[:,1]]])
        # Ties use a deterministic half-up convention. Geometry is invariant
        # to joint orthogonal transform except for quantization-boundary noise.
        return tuple(int(q) for q in np.floor(np.clip(v,-1.,1.)/self.step+.5+1e-10))


@dataclass(frozen=True)
class AtlasObservation:
    binding:RoleBinding
    code:tuple[int,...]
    future:tuple[float,...]
    # The source snapshot is pinned by schema and anchor store at measurement.
    store_digest:str


def observation(schema,store,binding,future):
    y=tuple(float(v) for v in future)
    if not 1<=len(y)<=MAX_TARGETS or not all(math.isfinite(v) for v in y):raise ValueError("invalid actual future")
    return AtlasObservation(binding,schema.encode(store,binding),y,store.digest)


def _data(schema,rows):
    rows=tuple(rows)
    if not 4<=len(rows)<=MAX_RECORDS:raise ValueError("invalid sample bound")
    events=[r.binding.event for r in rows];worlds=[r.binding.world for r in rows]
    if len(set(events))!=len(events) or len(set(worlds))<3:
        raise ValueError("distinct events and independent worlds required")
    x=np.asarray([r.code for r in rows],dtype=float)*schema.step
    y=np.asarray([r.future for r in rows],dtype=float)
    if (x.shape!=(len(rows),schema.count) or y.ndim!=2 or not 1<=y.shape[1]<=MAX_TARGETS
            or not np.isfinite(x).all() or not np.isfinite(y).all()
            or np.max(np.abs(x))>1+schema.step/2+1e-9
            or any(r.binding.schema!=schema.roles or not _id(r.store_digest) or
                   any(type(q) is not int for q in r.code) for r in rows)):
        raise ValueError("invalid atlas evidence")
    counts=defaultdict(int);pins={}
    for r in rows:
        w=r.binding.world;counts[w]+=1
        if pins.setdefault(w,r.store_digest)!=r.store_digest:raise ValueError("mixed anchor snapshots in world")
    weight=np.asarray([1/counts[w] for w in worlds],dtype=float);weight/=weight.sum()
    return x,y,weight,set(worlds),set(events)


def _stats(x,w):
    mean=w@x;std=np.sqrt(w@((x-mean)**2))
    return mean,np.maximum(std,1e-6)


def _loss(y,p,w):
    return float(w@np.mean((y-p)**2,axis=1))


def _ridge(x,y,w,cols,reg):
    z=x[:,cols]
    if not cols:return np.empty((0,y.shape[1]))
    return np.linalg.solve(z.T@(w[:,None]*z)+reg*np.eye(len(cols)),z.T@(w[:,None]*y))


@dataclass(frozen=True)
class FacetModel:
    schema:PairSchema
    role_snapshot:str
    facets:tuple[int,...]
    center:np.ndarray
    scale:np.ndarray
    target_center:np.ndarray
    target_scale:np.ndarray
    weights:np.ndarray
    calibration_loss:float
    full_loss:float
    null_loss:float
    promoted:bool
    _ix:np.ndarray=field(init=False,repr=False,compare=False)

    def __post_init__(self):
        k=len(self.facets);object.__setattr__(self,"_ix",self.schema.indices(self.facets))
        if (self.center.shape!=(k,) or self.scale.shape!=(k,) or self.target_center.ndim!=1
                or self.target_scale.shape!=self.target_center.shape
                or self.weights.shape!=(k,len(self.target_center))
                or not 1<=len(self.target_center)<=MAX_TARGETS
                or not _id(self.role_snapshot)
                or any(not np.isfinite(x).all() for x in (self.center,self.scale,self.target_center,self.target_scale,self.weights))
                or np.any(self.scale<=0) or np.any(self.target_scale<=0)
                or any(not math.isfinite(x) or x<0 for x in (self.calibration_loss,self.full_loss,self.null_loss))
                or type(self.promoted) is not bool):
            raise ValueError("invalid model")
        for name in ("center","scale","target_center","target_scale","weights"):
            object.__setattr__(self,name,_frozen(getattr(self,name)))

    def code(self,store,binding):
        return self.schema._encode_indices(store,binding,self._ix)

    def predict_code(self,code):
        q=np.asarray(code,dtype=float)
        if (q.shape!=(len(self.facets),) or not np.isfinite(q).all() or np.any(q!=np.floor(q))
                or np.any(np.abs(q*self.schema.step)>1+self.schema.step/2+1e-9)):
            raise ValueError("invalid compact code")
        return ((q*self.schema.step-self.center)/self.scale@self.weights)*self.target_scale+self.target_center

    def predict(self,store,binding):
        return self.predict_code(self.code(store,binding))

    def payload(self):
        return dict(version=1,roles=list(self.schema.roles),step=self.schema.step,role_snapshot=self.role_snapshot,
                    facets=list(self.facets),center=self.center.tolist(),scale=self.scale.tolist(),
                    target_center=self.target_center.tolist(),target_scale=self.target_scale.tolist(),weights=self.weights.tolist(),
                    calibration_loss=self.calibration_loss,full_loss=self.full_loss,null_loss=self.null_loss,promoted=self.promoted)

    def checkpoint(self):
        p=self.payload();digest=sha256(_json(p)).hexdigest()
        return _json(dict(payload=p,sha256=digest)),digest


@dataclass(frozen=True)
class AtlasFit:
    model:FacetModel
    full:FacetModel
    selection_path:tuple[tuple[int,float],...]
    selection_null:float
    selection_full:float
    train_worlds:int
    select_worlds:int
    calibration_worlds:int
    candidates_evaluated:int


def fit_atlas(schema,role_snapshot,train,selection,calibration,*,max_facets=12,retained_gain=.96,
              calibration_gain=.05,reg=.02):
    """Train-only forward residual pursuit; selection picks smallest model
    retaining a fraction of dense-validation skill. Independent calibration
    checks both skill and compression. If it fails, expose dense fallback.
    No test worlds, true relevant-pair labels or role names enter fit.
    """
    if (not _id(role_snapshot) or type(max_facets) is not int or not 1<=max_facets<=schema.count
            or not 0<retained_gain<=1 or not 0<=calibration_gain<1 or not math.isfinite(reg) or reg<=0):
        raise ValueError("invalid fit budget")
    x,y,w,tw,te=_data(schema,train)
    sx,sy,sw,vw,ve=_data(schema,selection)
    cx,cy,cw,aw,ae=_data(schema,calibration)
    if (tw&vw or tw&aw or vw&aw or te&ve or te&ae or ve&ae
            or y.shape[1]!=sy.shape[1] or y.shape[1]!=cy.shape[1]):
        raise ValueError("leaking world/event partitions")
    xm,xs=_stats(x,w);ym,ys=_stats(y,w)
    a=(x-xm)/xs;b=(y-ym)/ys
    v=(sx-xm)/xs;vy=(sy-ym)/ys
    c=(cx-xm)/xs;cy=(cy-ym)/ys
    all_cols=tuple(range(schema.count))
    dense=_ridge(a,b,w,all_cols,reg)
    null=_loss(vy,np.zeros_like(vy),sw);full=_loss(vy,v@dense,sw)
    cnull=_loss(cy,np.zeros_like(cy),cw);cfull=_loss(cy,c@dense,cw)
    # OMP-style multi-target residual correlation. Training only, followed
    # by independent validation of entire nested path.
    chosen=[];path=[];models=[];res=b.copy()
    for _ in range(max_facets):
        scores=np.sum((a.T@(w[:,None]*res))**2,axis=1)
        if chosen:scores[chosen]=-np.inf
        pick=int(np.argmax(scores));chosen.append(pick)
        cols=tuple(chosen);coef=_ridge(a,b,w,cols,reg);res=b-a[:,cols]@coef
        loss=_loss(vy,v[:,cols]@coef,sw)
        models.append((cols,coef,loss));path.append((len(cols),loss))
    target=null-retained_gain*max(0.,null-full)
    passing=[m for m in models if m[2]<=target]
    # Do NOT select on calibration; evaluate the single frozen choice.
    cols,coef,vloss=passing[0] if passing else min(models,key=lambda m:(m[2],len(m[0])))
    closs=_loss(cy,c[:,cols]@coef,cw)
    cap=cnull-retained_gain*max(0.,cnull-cfull)
    promote=bool(passing and len(cols)<schema.count and null>full and
                 closs<=cap and cnull>1e-12 and 1-closs/cnull>=calibration_gain)
    dense_model=FacetModel(schema,role_snapshot,all_cols,xm,xs,ym,ys,dense,cfull,cfull,cnull,False)
    model=(FacetModel(schema,role_snapshot,cols,xm[list(cols)],xs[list(cols)],ym,ys,coef,closs,cfull,cnull,True)
           if promote else dense_model)
    return AtlasFit(model,dense_model,tuple(path),null,full,len(tw),len(vw),len(aw),len(models))


def fit_fixed(schema,role_snapshot,rows,facets,*,reg=.02):
    """Dimension-matched fixed/random baseline, fit on training only."""
    x,y,w,_,_=_data(schema,rows);cols=tuple(facets);schema.indices(cols)
    if not cols:raise ValueError("empty fixed facet")
    xm,xs=_stats(x,w);ym,ys=_stats(y,w)
    coef=_ridge((x-xm)/xs,(y-ym)/ys,w,cols,reg)
    return FacetModel(schema,role_snapshot,cols,xm[list(cols)],xs[list(cols)],ym,ys,coef,0.,0.,0.,False)


def restore_atlas(blob,*,expected_digest,role_snapshot):
    if type(blob) is not bytes or len(blob)>MAX_BYTES:raise ValueError("atlas checkpoint bound")
    env=json.loads(blob,object_pairs_hook=_unique,parse_constant=lambda v:(_ for _ in ()).throw(ValueError(v)))
    if type(env) is not dict or set(env)!={"payload","sha256"}:raise ValueError("atlas envelope")
    p=env["payload"];digest=sha256(_json(p)).hexdigest()
    keys={"version","roles","step","role_snapshot","facets","center","scale","target_center","target_scale","weights","calibration_loss","full_loss","null_loss","promoted"}
    if (type(p) is not dict or set(p)!=keys or digest!=env["sha256"] or digest!=expected_digest
            or type(p["version"]) is not int or p["version"]!=1 or p["role_snapshot"]!=role_snapshot):
        raise ValueError("atlas schema/digest/scope mismatch")
    schema=PairSchema(tuple(p["roles"]),p["step"])
    m=FacetModel(schema,role_snapshot,tuple(p["facets"]),*(np.asarray(p[k],dtype=float) for k in
                ("center","scale","target_center","target_scale","weights")),
                p["calibration_loss"],p["full_loss"],p["null_loss"],p["promoted"])
    if m.checkpoint()!=(blob,digest):raise ValueError("noncanonical or altered atlas checkpoint")
    return m


@dataclass(frozen=True)
class Lookup:
    matches:tuple[str,...]
    candidates:int
    dot_products:int
    complete:bool


class ReversibleAtlasIndex:
    """Compact candidate keys + exact full quantized address from shared anchors.
    No raw coordinate is deleted; exact lookup never declares a hash or
    compact collision equivalent. Refuse an over-budget bucket instead of
    silently returning a partial complete answer. The anchor store is pinned.
    """
    def __init__(self,model,store,*,limit=MAX_RECORDS):
        if type(limit) is not int or not 1<=limit<=MAX_RECORDS:raise ValueError("invalid index budget")
        self.model=model;self.store=store;self.limit=limit
        self._records={};self._buckets=defaultdict(set)
        self._omitted=tuple(i for i in range(model.schema.count) if i not in model.facets)
        self._missing_ix=model.schema.indices(self._omitted)
        self.writes=0

    def add(self,binding):
        if binding.event in self._records or len(self._records)>=self.limit:raise ValueError("replay or full index")
        code=self.model.code(self.store,binding)
        self._records[binding.event]=(binding,code);self._buckets[code].add(binding.event)
        self.writes+=1

    def remove(self,event):
        binding,code=self._records.pop(event);bucket=self._buckets[code];bucket.remove(event)
        if not bucket:del self._buckets[code]
        self.writes+=1

    def exact(self,binding,*,max_candidates=MAX_CANDIDATES):
        if type(max_candidates) is not int or not 0<=max_candidates<=MAX_CANDIDATES:raise ValueError("invalid lookup budget")
        m=self.model;code=m.code(self.store,binding);bucket=self._buckets.get(code,())
        dots=len(m.facets)
        if len(bucket)>max_candidates:return Lookup((),len(bucket),dots,False)
        if not bucket:return Lookup((),0,dots,True)
        missing=None;found=[]
        for event in sorted(bucket):
            candidate,_=self._records[event]
            # Same immutable ordered references prove equality at any
            # resolution. Otherwise verify ALL omitted facet coordinates.
            if candidate.anchors==binding.anchors or not self._omitted:
                found.append(event);continue
            if missing is None:
                missing=m.schema._encode_indices(self.store,binding,self._missing_ix);dots+=len(self._omitted)
            address=m.schema._encode_indices(self.store,candidate,self._missing_ix);dots+=len(self._omitted)
            if address==missing:found.append(event)
        return Lookup(tuple(found),len(bucket),dots,True)

    @property
    def coordinate_payload_bytes(self):
        # Logical i16 descriptor payload, NOT Python heap or whole store size.
        return 2*len(self.model.facets)*len(self._records)

    @property
    def dense_coordinate_payload_bytes(self):
        return 2*self.model.schema.count*len(self._records)
