"""RFC18: persistent functional readouts, recurrent geometric operators,
and terminal paired compositional credit. Research sidecar to RFC17.

The external caller supplies observed, role-bound before/after geometries
and action IDs. Neither action semantics nor hidden context labels are
inferred from truth. Forecasts are issued before terminal observations.
"""
from dataclasses import dataclass,field
import json
import math
import numpy as np

from semantic_atlas import PairSchema,_json,_unique,_id
from emergent_roles import _frozen
from morphogenesis import validate_features,primitives,design,pair_codes
from semantic_genome import digest,hex_id
from functional_modularity import (ModularGenome,restore as restore_modular,
                                   atom_bank)
from atlas_adaptation import MAX_CHECKPOINT_BYTES

MAX_DIM=16
MAX_FEATURES=24
MAX_PAIRS=48
MAX_ROWS=128
MAX_ROWS_TOTAL=8192
MAX_WORLDS=512
MAX_FITS=32
MAX_OPERATORS=48
MAX_VERSIONS=4
MAX_DIRECTIONS=64
MAX_RANK=4
MAX_HOPS=6
STATE_LIMIT=8.
GAIN_LIMIT=2.5
RISK_LIMIT=.5
FIT=2
SELECT=2
CAL=3
CREDIT_DECAY=.78
MIX_DECAY=.88
RIDGE=1e-6


def _finite(x,shape=None):
    a=np.asarray(x,dtype=float)
    if (shape is not None and a.shape!=shape) or not np.isfinite(a).all():
        raise ValueError("invalid numeric state")
    return a


def _loss(a,b):
    v=float(np.mean((a-b)**2))
    if not math.isfinite(v):raise ValueError("nonfinite loss")
    return v


@dataclass(frozen=True)
class Channel:
    id:str
    features:tuple
    vector:np.ndarray
    source:str

    def payload(self):
        return dict(id=self.id,features=self.features,vector=self.vector.tolist(),source=self.source)


@dataclass(frozen=True,eq=False)
class OperatorFrame:
    """Immutable coordinate frame. Source-bound atom frames use only
    pre-existing RFC17 genes; direct pair frames are explicit controls.
    """
    schema:PairSchema
    pin:str
    channels:tuple
    source_digest:str|None=None
    charts:tuple=()
    id:str=field(init=False)
    features:tuple=field(init=False,repr=False)
    cols:tuple=field(init=False,repr=False)

    def __post_init__(self):
        if (not _id(self.pin) or type(self.channels) is not tuple or not 1<=len(self.channels)<=MAX_DIM
                or len({c.id for c in self.channels})!=len(self.channels)
                or (self.source_digest is not None and not hex_id(self.source_digest))
                or type(self.charts) is not tuple or self.charts!=tuple(sorted(set(self.charts)))
                or any(not hex_id(k) for k in self.charts)
                or bool(self.charts)!=(self.source_digest is not None)):
            raise ValueError("operator frame scope")
        frozen=[]
        for c in self.channels:
            validate_features(self.schema,c.features)
            a=_finite(c.vector,(len(c.features),))
            if not hex_id(c.id) or not _id(c.source) or np.max(np.abs(a))>1.000000001 or not np.any(a):
                raise ValueError("invalid frame direction")
            frozen.append(Channel(c.id,c.features,_frozen(a),c.source))
        fs=tuple(sorted({f for c in frozen for f in c.features}));cs=primitives(fs)
        if len(fs)>MAX_FEATURES or len(cs)>MAX_PAIRS:raise ValueError("operator frame budget")
        object.__setattr__(self,"channels",tuple(frozen));object.__setattr__(self,"features",fs)
        object.__setattr__(self,"cols",cs);object.__setattr__(self,"id",digest(self.payload()))

    @property
    def dim(self):return len(self.channels)

    def payload(self):
        return dict(roles=self.schema.roles,step=self.schema.step,pin=self.pin,
                    channels=[c.payload() for c in self.channels],source_digest=self.source_digest,charts=self.charts)

    @classmethod
    def coordinates(cls,schema,pin,features):
        fs=tuple(sorted(set(features)))
        channels=tuple(Channel(digest([schema.digest,pin,f]),(f,),np.ones(1),"explicit-coordinate") for f in fs)
        return cls(schema,pin,channels)

    @classmethod
    def from_modular(cls,source,chart_ids):
        if type(source) is not ModularGenome:raise ValueError("RFC17 source required")
        _,h=source.checkpoint();keys=tuple(sorted(set(chart_ids)))
        if not keys or not set(keys)<=set(source.by_id):raise ValueError("unbound source chart")
        genes={k:source.genes[k] for c in keys for k in source.by_id[c].genes}
        channels=tuple(Channel(a.id,a.features,a.vector,a.source) for a in atom_bank(genes))
        return cls(source.schema,source.pin,channels,h,keys)

    def measure(self,store,bindings):
        bindings=tuple(bindings);events=tuple(b.event for b in bindings)
        if not 1<=len(events)<=MAX_ROWS or len(set(events))!=len(events):raise ValueError("observation rows")
        ix=self.schema.indices(self.cols)
        q=np.asarray([pair_codes(self.schema,store,b,ix) for b in bindings])
        x=design(q,self.cols,self.features,self.schema.step);pos={f:i for i,f in enumerate(self.features)}
        values=np.column_stack([x[:,[pos[f] for f in c.features]]@c.vector for c in self.channels])
        return Observation(self.id,store.world,events,store.digest,values)

    @classmethod
    def read(cls,p):
        if type(p) is not dict or set(p)!={"roles","step","pin","channels","source_digest","charts"}:raise ValueError("frame payload")
        obj=cls(PairSchema(tuple(p["roles"]),p["step"]),p["pin"],
                tuple(Channel(c["id"],tuple(tuple(f) for f in c["features"]),np.asarray(c["vector"]),c["source"])
                      for c in p["channels"]),p["source_digest"],tuple(p["charts"]))
        if _json(obj.payload())!=_json(p):raise ValueError("noncanonical frame")
        if obj.source_digest is None and _json(obj.payload())!=_json(cls.coordinates(obj.schema,obj.pin,obj.features).payload()):
            raise ValueError("unbound explicit coordinate")
        return obj


@dataclass(frozen=True,eq=False)
class Observation:
    frame:str
    world:str
    events:tuple
    geometry:str
    values:np.ndarray

    def __post_init__(self):
        a=_finite(self.values)
        if (not hex_id(self.frame) or not _id(self.world) or not hex_id(self.geometry)
                or type(self.events) is not tuple or not 1<=len(self.events)<=MAX_ROWS
                or len(set(self.events))!=len(self.events) or not all(_id(e) for e in self.events)
                or a.ndim!=2 or a.shape[0]!=len(self.events) or not 1<=a.shape[1]<=MAX_DIM
                or np.max(np.abs(a))>STATE_LIMIT):
            raise ValueError("invalid observed state")
        object.__setattr__(self,"values",_frozen(a))

    def payload(self):
        return dict(frame=self.frame,world=self.world,events=self.events,geometry=self.geometry,values=self.values.tolist())

    @classmethod
    def read(cls,p):
        if type(p) is not dict or set(p)!={"frame","world","events","geometry","values"}:raise ValueError("observation payload")
        return cls(p["frame"],p["world"],tuple(p["events"]),p["geometry"],np.asarray(p["values"]))


@dataclass(frozen=True,eq=False)
class FrozenReadout:
    id:str
    chart:str
    atoms:tuple
    decoder:np.ndarray
    bias:np.ndarray


class PersistentDecoderAtlas:
    """First-class readout views of already-certified RFC17 decoders.
    They share source atom evaluations; no new materialized Gene is
    created. Source checkpoint remains authoritative and byte-identical.
    """
    def __init__(self,source):
        if type(source) is not ModularGenome:raise ValueError("RFC17 source required")
        blob,h=source.checkpoint()
        m=restore_modular(blob,expected_digest=h,role_snapshot=source.pin)
        self.source_blob=blob;self.source_digest=h;self.schema=m.schema;self.pin=m.pin
        self.atoms={};self.readouts={};known={};rs=iter(json.loads(r) for r in m.receipts)
        for c in m.charts:
            if c.kind!="import":
                r=next(rs);a=r.get("abstraction")
                if a is not None:
                    by={t.id:t for t in atom_bank(known)};keys=tuple(t["id"] for t in a["atoms"])
                    for k in keys:self.atoms[k]=by[k]
                    dec=_frozen(np.asarray(a["decoder"]));bias=_frozen(np.asarray(a["bias"]))
                    ident=digest([h,c.id,keys,dec.tolist(),bias.tolist()])
                    self.readouts[c.id]=FrozenReadout(ident,c.id,keys,dec,bias)
            known.update((k,m.genes[k]) for k in c.genes)

    def predict(self,store,bindings,charts):
        bindings=tuple(bindings);charts=tuple(charts)
        if (not charts or len(charts)>MAX_DIM or len(set(charts))!=len(charts)
                or not set(charts)<=set(self.readouts) or not 1<=len(bindings)<=MAX_ROWS
                or len({b.event for b in bindings})!=len(bindings)):
            raise ValueError("readout scope")
        keys=tuple(sorted({k for c in charts for k in self.readouts[c].atoms}))
        fs=tuple(sorted({f for k in keys for f in self.atoms[k].features}));cs=primitives(fs)
        if len(fs)>MAX_FEATURES or len(cs)>MAX_PAIRS:raise ValueError("readout geometry budget")
        ix=self.schema.indices(cs);q=np.asarray([pair_codes(self.schema,store,b,ix) for b in bindings])
        x=design(q,cs,fs,self.schema.step);pos={f:i for i,f in enumerate(fs)}
        z={k:x[:,[pos[f] for f in self.atoms[k].features]]@self.atoms[k].vector for k in keys}
        out={c:_frozen(np.column_stack([z[k] for k in self.readouts[c].atoms])@self.readouts[c].decoder+self.readouts[c].bias)
             for c in charts}
        if not all(np.isfinite(v).all() for v in out.values()):raise ValueError("nonfinite readout")
        return out,dict(pair_products=len(bindings)*len(cs),atom_rows=len(bindings)*len(keys),
                        separate_atom_rows=len(bindings)*sum(len(self.readouts[c].atoms) for c in charts),
                        atom_macs=len(bindings)*sum(len(self.atoms[k].features) for k in keys),
                        decoder_macs=len(bindings)*sum(self.readouts[c].decoder.size for c in charts))


@dataclass(frozen=True,eq=False)
class Direction:
    id:str
    vector:np.ndarray


def direction(frame,v):
    a=_finite(v,(frame.dim,));norm=float(np.max(np.abs(a)))
    if norm<=1e-10:raise ValueError("degenerate direction")
    a=a/norm
    if a[int(np.argmax(np.abs(a)))]<0:a=-a
    # Canonicalize signed zero for content-addressed shared coordinates.
    a=np.where(a==0.,0.,a)
    return Direction(digest([frame.id,a.tolist()]),_frozen(a))


@dataclass(frozen=True,eq=False)
class Operator:
    id:str
    action:str
    mode:str
    directions:tuple
    decoder:np.ndarray
    offset:np.ndarray
    gain:float
    radius:float
    fit_coefficients:int
    calibration_loss:float

    def payload(self):
        return dict(id=self.id,action=self.action,mode=self.mode,directions=self.directions,decoder=self.decoder.tolist(),
                    offset=self.offset.tolist(),gain=self.gain,radius=self.radius,fit_coefficients=self.fit_coefficients,
                    calibration_loss=self.calibration_loss)


def _fit(x,y):
    # Equally weighted rows (audit worlds use equal row counts); caller
    # applies world weights by square-root weighting the centered data.
    g=x.T@x;lam=max(float(np.trace(g))/max(1,g.shape[0]),1e-12)*RIDGE
    return np.linalg.solve(g+lam*np.eye(g.shape[0]),x.T@y)


def _stack(pairs):
    x=np.vstack([a.values for a,b in pairs]);y=np.vstack([b.values for a,b in pairs])
    w=np.concatenate([np.full(len(a.events),1/(len(pairs)*len(a.events))) for a,b in pairs])
    return x,y,w


def _weighted_loss(pairs,apply):
    return float(np.mean([_loss(apply(a.values),b.values) for a,b in pairs]))


def _cue(value):
    if value is None:return "missing"
    if type(value) not in (int,float) or not math.isfinite(value) or not -1<=value<=1:raise ValueError("invalid context cue")
    return "negative" if value<-.2 else "positive" if value>.2 else "neutral"


@dataclass(frozen=True,eq=False)
class PathTicket:
    start:Observation
    actions:tuple
    cue:float|None
    versions:tuple
    prediction:np.ndarray
    base_prediction:np.ndarray
    mixture:tuple|None
    issued:bool
    radius:float
    alternatives:tuple
    ablations:tuple
    base_macs:int
    shadow_macs:int
    mix_macs:int
    base_calls:int
    shadow_calls:int


class OperatorMemory:
    """Chronological evidence replay. All operator versions and directions
    are immutable. Fitting and forecast closure share one replay namespace.
    The journal retains bounded latent observations and receipts, not raw
    anchors; the supplied store digests pin the observation provenance.
    """
    def __init__(self,frame,*,policy="contextual",factorization=True,source=None):
        if type(frame) is not OperatorFrame or policy not in ("contextual","global","latest","mixture") or type(factorization) is not bool:
            raise ValueError("operator policy")
        if frame.source_digest is not None:
            if type(source) is not ModularGenome:raise ValueError("missing pinned source")
            blob,h=source.checkpoint()
            # Verify the original source receipt lineage immediately, not
            # only on a later outer restore.
            checked=restore_modular(blob,expected_digest=h,role_snapshot=source.pin)
            if h!=frame.source_digest or _json(OperatorFrame.from_modular(checked,frame.charts).payload())!=_json(frame.payload()):
                raise ValueError("source frame substitution")
            self.source_blob=blob
        elif source is not None:raise ValueError("explicit frame cannot claim source")
        else:
            if _json(frame.payload())!=_json(OperatorFrame.coordinates(frame.schema,frame.pin,frame.features).payload()):
                raise ValueError("unbound explicit frame")
            self.source_blob=None
        self.frame=frame;self.policy=policy;self.factorization=factorization;self.operators={};self.actions={};self.directions={}
        self.credit={};self.mix_credit={};self.history=[];self.worlds=set();self.events=set();self.rows=0;self.fits=0;self.pending=None;self._journal_bytes=0

    def _check(self,o):
        if type(o) is not Observation or o.frame!=self.frame.id or o.values.shape[1]!=self.frame.dim:
            raise ValueError("observation frame")

    def _pair(self,x,y):
        self._check(x);self._check(y)
        if (x.world,x.events)!=(y.world,y.events):raise ValueError("unmatched observed terminal")

    def _fresh(self,inputs):
        inputs=tuple(inputs)
        for o in inputs:self._check(o)
        worlds=[o.world for o in inputs];ev=[e for o in inputs for e in o.events]
        if (len(set(worlds))!=len(worlds) or set(worlds)&self.worlds or len(ev)!=len(set(ev))
                or set(ev)&self.events or len(self.worlds)+len(worlds)>MAX_WORLDS
                or self.rows+len(ev)>MAX_ROWS_TOTAL):
            raise ValueError("replayed observation or journal capacity")

    def _commit(self,entry,inputs):
        # Preflight a conservative byte budget before mutation. Replay
        # records include both measured endpoints and full receipts.
        encoded=_json(entry);size=len(encoded)
        total=self._journal_bytes+size+len(self.source_blob or b"")+65536
        if total>MAX_CHECKPOINT_BYTES-1048576:raise ValueError("operator byte budget")
        self.history.append(json.loads(encoded));self._journal_bytes+=size;self.worlds.update(o.world for o in inputs)
        self.events.update(e for o in inputs for e in o.events);self.rows+=sum(len(o.events) for o in inputs)

    def _apply(self,op,x):
        if op.mode=="dense":return x+x@op.decoder+op.offset
        b=np.column_stack([self.directions[k].vector for k in op.directions])
        return x+(x@b)@op.decoder+op.offset

    def _macs(self,op):
        d=self.frame.dim
        return d*d if op.mode=="dense" else 2*d*len(op.directions)

    def fit(self,action,fit,select,calibrate):
        """Train-only factor discovery; disjoint selection/calibration.
        Every attempt consumes its evidence, including rejections.
        """
        if self.pending is not None or not _id(action) or self.fits>=MAX_FITS:raise ValueError("operator fit budget")
        parts=tuple(tuple(p) for p in (fit,select,calibrate))
        if tuple(map(len,parts))!=(FIT,SELECT,CAL):raise ValueError("operator evidence partitions")
        allpairs=sum(parts,())
        for a,b in allpairs:self._pair(a,b)
        inputs=[a for a,b in allpairs];self._fresh(inputs)
        tr,sv,ca=parts;d=self.frame.dim;x,y,w=_stack(tr);delta=y-x
        xm=w@x;dm=w@delta;xc=x-xm;dc=delta-dm
        root=np.sqrt(w)[:,None];full=_fit(xc*root,dc*root)
        candidates=[]
        def candidate(mode,dirs,mat):
            b=np.column_stack([q.vector for q in dirs]) if dirs else None
            decoder=mat if b is None else _fit((xc@b)*root,dc*root)
            matrix=decoder if b is None else b@decoder
            offset=dm-xm@matrix
            gain=float(np.linalg.norm(np.eye(d)+matrix,ord=2))
            if not all(np.isfinite(v).all() for v in (matrix,offset,decoder)) or gain>GAIN_LIMIT or np.max(np.abs(offset))>2:return
            def apply(v):return v+v@decoder+offset if b is None else v+(v@b)@decoder+offset
            loss=_weighted_loss(sv,apply);new=sum(q.id not in self.directions for q in dirs)
            params=d*d+d if b is None else decoder.size+d+new*d
            candidates.append(dict(mode=mode,dirs=dirs,decoder=decoder,offset=offset,gain=gain,
                                   loss=loss,params=params,new=new,apply=apply))
        candidate("dense",(),full)
        # Signal-weighted latent direction discovery on the TRAIN-only
        # residual map. Normalizing every coefficient column before
        # pivoting can promote a near-zero/noise-dominated column.
        ds=[]
        if self.factorization:
            u,svd,_=np.linalg.svd(full,full_matrices=False)
            limit=min(MAX_RANK,max(0,d-1))
            candidates_v=[u[:,j] for j in range(limit) if svd[j]>max(1e-10,1e-5*svd[0])]
        else:candidates_v=[]
        for v in candidates_v:
            q=direction(self.frame,v)
            if q.id not in {a.id for a in ds}:ds.append(q)
            candidate("factor",tuple(ds),None)
        # Greedy reuse of prior first-class directions. Training-only rank
        # pursuit, not a held-out-outcome search or truth orientation.
        chosen=[];left=dict(self.directions);res=dc.copy()
        for _ in range(min(MAX_RANK,max(0,d-1),len(left)) if self.factorization else 0):
            def score(k):
                z=xc@left[k].vector
                return float(np.sum((z@(w[:,None]*res))**2)/max(w@(z*z),1e-15))
            key=min(left,key=lambda k:(-score(k),k));chosen.append(left.pop(key))
            b=np.column_stack([q.vector for q in chosen])
            res=dc-(xc@b)@_fit((xc@b)*root,dc*root)
            candidate("factor",tuple(chosen),None)
        null=_weighted_loss(sv,lambda v:v);cn=_weighted_loss(ca,lambda v:v)
        mean=w@y
        constant_cal=float(np.mean([_loss(np.broadcast_to(mean,b.values.shape),b.values) for a,b in ca]))
        dense=next((v for v in candidates if v["mode"]=="dense"),None)
        best=min((v["loss"] for v in candidates),default=None)
        feasible=[] if best is None else [v for v in candidates if v["loss"]<=best+.005*null+1e-12]
        winner=min(feasible,key=lambda v:(v["params"],v["new"],v["loss"],v["mode"],
                                         tuple(q.id for q in v["dirs"]))) if feasible else None
        old=self.actions.get(action,())
        oldloss=min((_weighted_loss(ca,lambda x,op=self.operators[k]:self._apply(op,x)) for k in old),default=None)
        dense_cal=_weighted_loss(ca,dense["apply"]) if dense is not None else None
        per=[];op=None;reasons=[]
        if winner is None or dense is None:reasons.append("unstable_fit")
        if len(self.operators)>=MAX_OPERATORS or len(old)>=MAX_VERSIONS:reasons.append("operator_capacity")
        if winner is not None:
            per=[dict(world=a.world,loss=_loss(winner["apply"](a.values),b.values),null=_loss(a.values,b.values),
                      constant=_loss(np.broadcast_to(mean,b.values.shape),b.values)) for a,b in ca]
            loss=float(np.mean([r["loss"] for r in per]));radius=float(max(np.sqrt(r["loss"]) for r in per))
            if min(cn,constant_cal)<=1e-10 or loss>=.85*min(cn,constant_cal) or any(
                    min(r["null"],r["constant"])<=1e-10 or r["loss"]>=.9*min(r["null"],r["constant"]) for r in per):
                reasons.append("no_calibrated_skill")
            if dense_cal is None or loss>dense_cal+.02*cn+1e-12:reasons.append("flat_control")
            if oldloss is not None and loss>=.9*oldloss:reasons.append("no_new_version_benefit")
            if radius>RISK_LIMIT:reasons.append("risk")
            if len(self.directions)+winner["new"]>MAX_DIRECTIONS:reasons.append("direction_capacity")
            ids=tuple(q.id for q in winner["dirs"])
            if not reasons:
                ident=digest([self.frame.id,action,ids,winner["decoder"].tolist(),winner["offset"].tolist(),
                              [a.world for a,b in allpairs]])
                op=Operator(ident,action,winner["mode"],ids,_frozen(winner["decoder"]),_frozen(winner["offset"]),
                            winner["gain"],radius,winner["params"],loss)
        receipt=dict(action=action,accepted=op is not None,operator=None if op is None else op.payload(),
                     reasons=reasons,mode=None if winner is None else winner["mode"],
                     new_directions=None if winner is None else winner["new"],
                     reused_directions=None if winner is None else len(winner["dirs"])-winner["new"],
                     selection_null=null,selection_loss=None if winner is None else winner["loss"],
                     dense_selection=None if dense is None else dense["loss"],calibration_null=cn,
                     dense_calibration=dense_cal,old_calibration=oldloss,constant_calibration=constant_cal,calibration=per,
                     fit_coefficients=None if winner is None else winner["params"],
                     full_coefficients=d*d+d,
                     partitions=[[a.world for a,b in part] for part in parts],
                     direction_ids=[] if winner is None else [q.id for q in winner["dirs"]])
        entry=dict(kind="fit",action=action,parts=[[[a.payload(),b.payload()] for a,b in part] for part in parts],receipt=receipt)
        self._commit(entry,inputs);self.fits+=1
        if op is not None:
            for q in winner["dirs"]:self.directions.setdefault(q.id,q)
            self.operators[op.id]=op;self.actions[action]=old+(op.id,)
        return receipt

    def _value(self,action,version,cell):
        def view(scope):
            n,v=self.credit.get((action,scope,version),(0,0.))
            return n,v
        n,g=view("all")
        if self.policy=="global":return g
        if self.policy=="latest":return 0.
        k,v=view(cell);weight=k/(k+1.5)
        return weight*v+(1-weight)*.35*g

    def _versions(self,action,cell):
        keys=self.actions.get(action,())
        if not keys:raise ValueError("unobserved action")
        # Prefer latest only at a score tie; no hidden regime or outcome
        # reaches this selection.
        rank=tuple(sorted(keys,key=lambda k:(-self._value(action,k,cell),-keys.index(k),k)))
        return rank[0],rank[1] if len(rank)>1 else None

    def _mix_value(self,action,first,second,cell):
        # Discounted endpoint-optimal interpolation, learned ONLY after
        # a matched terminal receipt. Not a calibrated probability.
        n,s=self.mix_credit.get((action,first,second,"all"),(0.,0.))
        prior=(s+1)/(n+2)
        n,s=self.mix_credit.get((action,first,second,cell),(0.,0.))
        return float((s+2*prior)/(n+2))

    def _roll(self,values,versions,radius=0.,*,prefix=None):
        """Actual ordered recurrence. Cached prefixes are used for matched
        counterfactual suffixes. No intermediate ground truth is inserted.
        """
        x=values;macs=0;calls=0
        for key in versions:
            if key is not None:
                op=self.operators[key]
                x=self._apply(op,x);radius=op.gain*radius+op.radius
                macs+=len(values)*self._macs(op);calls+=1
                if (not np.isfinite(x).all() or np.max(np.abs(x))>STATE_LIMIT
                        or not math.isfinite(radius) or radius>RISK_LIMIT):
                    return None,float(min(radius,RISK_LIMIT+1)) if math.isfinite(radius) else RISK_LIMIT+1,macs,calls
            if prefix is not None:prefix.append((x,radius))
        return _frozen(x),radius,macs,calls

    def issue(self,start,actions,cue=None):
        if self.pending is not None:raise ValueError("live operator ticket")
        self._fresh((start,));cell=_cue(cue)
        if type(actions) is not tuple or not 1<=len(actions)<=MAX_HOPS or any(not _id(a) for a in actions):
            raise ValueError("operator path budget")
        choices={a:self._versions(a,cell) for a in dict.fromkeys(actions)}
        ids=tuple(choices[a][0] for a in actions)
        prefix=[(start.values,0.)]
        pred,radius,base,calls=self._roll(start.values,ids,prefix=prefix)
        alternatives=[];ablations=[];shadow=scalls=0
        if pred is not None:
            # One grouped counterfactual per action: all repeated
            # occurrences use the same rival, then exactly one credit
            # update per action/version pair and terminal world.
            for action,(_,rival) in choices.items():
                if rival is None:continue
                first=actions.index(action);x,e=prefix[first]
                suffix=tuple(rival if a==action else k for a,k in zip(actions[first:],ids[first:]))
                alt,ar,cost,n=self._roll(x,suffix,e)
                shadow+=cost;scalls+=n
                alternatives.append((action,rival,alt,ar))
            # Occurrence-level identity ablation is diagnostic only;
            # it never rewards a model for deleting an observed action.
            for i,key in enumerate(ids):
                x,e=prefix[i];alt,_,cost,n=self._roll(x,(None,)+ids[i+1:],e)
                shadow+=cost;scalls+=n;ablations.append(alt)
        issued=pred is not None
        hard=start.values if pred is None else pred
        forecast=hard;mix=None;mix_macs=0
        # With one ambiguous action group, preserve uncertainty as a
        # convex combination of two COMPLETE recurrent paths. For multiple
        # ambiguous groups, remain discrete (no exponential combinations).
        if self.policy=="mixture" and len(alternatives)==1 and alternatives[0][2] is not None:
            action,rival,alt,ar=alternatives[0];primary=ids[actions.index(action)]
            first,second=sorted((primary,rival));alpha=self._mix_value(action,first,second,cell)
            u,v=(hard,alt) if primary==first else (alt,hard)
            forecast=_frozen(alpha*u+(1-alpha)*v);mix=(action,first,second,alpha)
            mix_macs=2*len(start.events)*self.frame.dim
            radius=alpha*radius+(1-alpha)*ar if primary==first else alpha*ar+(1-alpha)*radius
        t=PathTicket(start,actions,cue,ids,forecast,hard,mix,issued,radius,
                     tuple(alternatives),tuple(ablations),base,shadow,mix_macs,calls,scalls)
        self.pending=t
        return t

    def observe(self,ticket,outcome):
        if ticket is not self.pending:raise ValueError("unmatched operator receipt")
        t=ticket;self._pair(t.start,outcome)
        future=outcome.values;loss=_loss(t.prediction,future);hard_loss=_loss(t.base_prediction,future);null=_loss(t.start.values,future)
        cell=_cue(t.cue);comp=[];updates=[];mix_updates=[];mix_target=None
        for action,rival,pred,ar in t.alternatives:
            if pred is None:
                comp.append(dict(action=action,rival=rival,loss=None,advantage=None,radius=ar));continue
            al=_loss(pred,future)
            adv=(al-hard_loss)/max(al,hard_loss,1e-8)
            issued=t.versions[t.actions.index(action)]
            comp.append(dict(action=action,issued=issued,rival=rival,loss=al,advantage=adv,radius=ar))
            for scope in ("all",cell):
                for key,value in ((issued,adv),(rival,-adv)):
                    ck=(action,scope,key);n,v=self.credit.get(ck,(0,0.))
                    updates.append((ck,(min(64,n+1),CREDIT_DECAY*v+(1-CREDIT_DECAY)*value)))
        if t.mixture is not None:
            action,first,second,alpha=t.mixture
            _,rival,alt,_=t.alternatives[0];primary=t.versions[t.actions.index(action)]
            u,v=(t.base_prediction,alt) if primary==first else (alt,t.base_prediction)
            delta=u-v;den=float(np.sum(delta*delta))
            if den>1e-12:
                mix_target=float(np.clip(np.sum((future-v)*delta)/den,0.,1.))
                for scope in ("all",cell):
                    key=(action,first,second,scope);n,s=self.mix_credit.get(key,(0.,0.))
                    mix_updates.append((key,(MIX_DECAY*n+1.,MIX_DECAY*s+mix_target)))
        ablations=[None if p is None else _loss(p,future)-hard_loss for p in t.ablations]
        hard_reference=min([hard_loss]+[p["loss"] for p in comp if p["loss"] is not None])
        reference=min(loss,hard_reference)
        rec=dict(world=t.start.world,actions=t.actions,versions=t.versions,issued=t.issued,cue=t.cue,
                 loss=loss,hard_loss=hard_loss,null=null,radius=t.radius,alternatives=comp,ablation_delta=ablations,
                 mixture=t.mixture,mix_target=mix_target,hard_regret=hard_loss-hard_reference,
                 regret=loss-reference,base_macs=t.base_macs,shadow_macs=t.shadow_macs,mix_macs=t.mix_macs,
                 base_calls=t.base_calls,shadow_calls=t.shadow_calls,credit_updates=len(updates),
                 prediction_digest=digest(t.prediction.tolist()))
        entry=dict(kind="path",start=t.start.payload(),terminal=outcome.payload(),actions=t.actions,cue=t.cue,receipt=rec)
        self._commit(entry,(t.start,))
        for k,v in updates:self.credit[k]=v
        for k,v in mix_updates:self.mix_credit[k]=v
        self.pending=None
        return rec

    def state(self):
        return dict(operators=[v.payload() for v in self.operators.values()],
                    directions=[dict(id=k,vector=v.vector.tolist()) for k,v in sorted(self.directions.items())],
                    actions=[[k,v] for k,v in sorted(self.actions.items())],
                    credit=[[a,c,k,n,v] for (a,c,k),(n,v) in sorted(self.credit.items())],
                    mix_credit=[[a,k,l,c,n,v] for (a,k,l,c),(n,v) in sorted(self.mix_credit.items())],
                    rows=self.rows,fits=self.fits,worlds=len(self.worlds),events=len(self.events))

    def checkpoint(self):
        if self.pending is not None:raise ValueError("live operator ticket")
        p=dict(version=1,frame=self.frame.payload(),policy=self.policy,factorization=self.factorization,
               source=None if self.source_blob is None else json.loads(self.source_blob),
               journal=self.history,state_digest=digest(self.state()))
        h=digest(p);blob=_json(dict(payload=p,sha256=h))
        if len(blob)>MAX_CHECKPOINT_BYTES:raise ValueError("operator checkpoint budget")
        return blob,h


def restore(blob,*,expected_digest,frame_id,source_digest=None):
    """Replay the *observed* latent journal in order on the pinned frame.
    All selection, calibration, operator IDs and paired credit are
    recomputed. Forecast-only state may not be transplanted or rehashed
    to claim a different causal history. This verifies consistency, not
    authenticity of the external observations.
    """
    if type(blob) is not bytes or len(blob)>MAX_CHECKPOINT_BYTES:raise ValueError("operator checkpoint budget")
    env=json.loads(blob,object_pairs_hook=_unique,parse_constant=lambda v:(_ for _ in ()).throw(ValueError(v)))
    if type(env) is not dict or set(env)!={"payload","sha256"}:raise ValueError("operator envelope")
    p=env["payload"];h=digest(p)
    if (type(p) is not dict or set(p)!={"version","frame","policy","factorization","source","journal","state_digest"}
            or h!=expected_digest or h!=env["sha256"] or type(p["version"]) is not int or p["version"]!=1):
        raise ValueError("operator checkpoint scope")
    frame=OperatorFrame.read(p["frame"])
    if frame.id!=frame_id or frame.source_digest!=source_digest:raise ValueError("frame/source pin")
    source=None
    if p["source"] is not None:
        source=restore_modular(_json(p["source"]),expected_digest=source_digest,role_snapshot=frame.pin)
    m=OperatorMemory(frame,policy=p["policy"],factorization=p["factorization"],source=source)
    if type(p["journal"]) is not list or len(p["journal"])>MAX_WORLDS:raise ValueError("operator journal")
    for e in p["journal"]:
        if type(e) is not dict:raise ValueError("operator entry")
        if e.get("kind")=="fit":
            if set(e)!={"kind","action","parts","receipt"} or type(e["parts"]) is not list or len(e["parts"])!=3:
                raise ValueError("operator fit entry")
            parts=tuple(tuple((Observation.read(a),Observation.read(b)) for a,b in part) for part in e["parts"])
            m.fit(e["action"],*parts)
        elif e.get("kind")=="path":
            if set(e)!={"kind","start","terminal","actions","cue","receipt"}:raise ValueError("operator path entry")
            t=m.issue(Observation.read(e["start"]),tuple(e["actions"]),e["cue"])
            m.observe(t,Observation.read(e["terminal"]))
        else:raise ValueError("operator entry kind")
        if _json(m.history[-1])!=_json(e):raise ValueError("operator replay mismatch")
    if digest(m.state())!=p["state_digest"] or m.checkpoint()!=(blob,h):
        raise ValueError("operator state replay mismatch")
    return m
