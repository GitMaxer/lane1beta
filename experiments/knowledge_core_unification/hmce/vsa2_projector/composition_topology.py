"""Append-only qualified directed hyperedges and independently verified two-hop paths."""
from __future__ import annotations
from dataclasses import dataclass,asdict
import json
import numpy as np
from .composition import Frame,Signature,Operator,Model,Local,learn
from .semantic_atlas import _sha,_vec,_text,_dump
from .experience import _hex
from .intrinsic import upper_binomial
from .resonant_binding import MetabolicState

@dataclass(frozen=True)
class Cue:
    frame:Frame
    point:tuple
    source:str
    origin:str="observed"
    def __post_init__(self):
        if type(self.frame) is not Frame or self.origin!="observed":raise ValueError("observed input cue")
        _hex(self.source);object.__setattr__(self,"point",_vec(self.point))

@dataclass(frozen=True)
class ChainEvent:
    first:Signature
    second:Signature
    group:str
    sources:tuple
    left:tuple
    right:tuple
    intermediate:tuple
    side:tuple
    target:tuple
    origin:str="observed"
    def __post_init__(self):
        _text(self.group)
        if type(self.first) is not Signature or type(self.second) is not Signature:raise ValueError("chain signature evidence")
        if self.origin!="observed" or len(self.sources)!=5 or len(set(self.sources))!=5:raise ValueError("observed chain receipts")
        object.__setattr__(self,"sources",tuple(self.sources))
        for s in self.sources:_hex(s)
        for k in ("left","right","intermediate","side","target"):object.__setattr__(self,k,_vec(getattr(self,k)))

@dataclass(frozen=True)
class PathProof:
    first:str
    second:str
    groups:tuple
    sources:tuple
    pass_n:int
    n:int
    upper95:float
    error:float
    receipt:str
    @property
    def qualified(self):return self.n>=12 and self.upper95<=.25

def chain_assess(a,b,events):
    if a.signature.target!=b.signature.left or a.signature.context!=b.signature.context:
        raise ValueError("chain frame mismatch")
    passed=0;error=[];refused=0
    for e in events:
        if e.first!=a.signature or e.second!=b.signature:raise ValueError("chain event signature mismatch")
        p=a.compose(e.left,e.right)
        if p["point"] is None:refused+=1;continue
        z=b.compose(p["point"],e.side)
        if z["point"] is None:refused+=1;continue
        e1=float(np.linalg.norm(np.asarray(p["point"])-e.intermediate)/a.model.scale)
        e2=float(np.linalg.norm(np.asarray(z["point"])-e.target)/b.model.scale)
        error.append(e2);passed+=(e1<=.12 and e2<=.18)
    return dict(n=len(events),passed=passed,refused=refused,upper95=upper_binomial(len(events)-passed,len(events)),
                mean_supported_error=float(np.mean(error)) if error else None)

class Topology:
    """Explicit append-only owner. No native/HKB factual authority."""
    def __init__(self,namespace):
        self.namespace=_text(namespace);self._operators={};self._active={};self._paths={};self._groups=set();self._sources=set()
    def digest(self):
        return _sha([self.namespace,sorted(self._operators),sorted((str(k),v) for k,v in self._active.items()),
                     sorted((str(k),asdict(v)) for k,v in self._paths.items()),sorted(self._groups),sorted(self._sources)])
    def _lease(self,expected):
        if expected!=self.digest():raise ValueError("stale topology digest")
    def install(self,signature,fit,select,cal,*,expected):
        self._lease(expected)
        if signature.left.namespace!=self.namespace:raise ValueError("foreign namespace")
        # Logical edge identity uses exact versioned frames, not a mutable
        # chart ID. Revision is independently append-only within signature.
        old=self._active.get(signature);revision=self._operators[old].revision+1 if old else 1
        op,report,base=learn(signature,fit,select,cal,revision)
        if self._groups.intersection(op.groups) or self._sources.intersection(op.sources):raise ValueError("topology evidence replay")
        if not op.qualified:return op,report,base
        if len(self._operators)>=64:raise ValueError("operator budget")
        self._operators[op.digest]=op;self._active[signature]=op.digest
        self._groups.update(op.groups);self._sources.update(op.sources)
        return op,report,base
    def historical(self,digest):
        return self._operators[digest]
    def _chain_evidence(self,events):
        events=tuple(events);g=set();s=set()
        if not 12<=len(events)<=256:raise ValueError("bounded chain calibration")
        for e in events:
            if type(e) is not ChainEvent or e.group in g or s.intersection(e.sources) or e.group in self._groups or self._sources.intersection(e.sources):
                raise ValueError("chain evidence overlap")
            g.add(e.group);s.update(e.sources)
        return events,g,s
    def qualify_path(self,first,second,cal,*,expected):
        self._lease(expected)
        if (first,second) in self._paths:raise ValueError("path proof immutable")
        a,b=self.historical(first),self.historical(second)
        if first==second or a.signature.target in (a.signature.left,a.signature.right) or b.signature.target in (a.signature.left,a.signature.right,a.signature.target,b.signature.right):
            raise ValueError("bounded acyclic chain")
        events,g,s=self._chain_evidence(cal)
        r=chain_assess(a,b,events)
        proof=PathProof(first,second,tuple(sorted(g)),tuple(sorted(s)),r["passed"],r["n"],r["upper95"],
                        r["mean_supported_error"] if r["mean_supported_error"] is not None else 1e9,_sha([asdict(e) for e in events]))
        if proof.qualified:
            if len(self._paths)>=64:raise ValueError("path budget")
            self._paths[(first,second)]=proof;self._groups.update(g);self._sources.update(s)
        return proof,r
    def evaluate_path(self,proof,held):
        if self._paths.get((proof.first,proof.second))!=proof:raise ValueError("unknown qualified proof")
        e,_,_=self._chain_evidence(held)
        return chain_assess(self.historical(proof.first),self.historical(proof.second),e)
    def navigate(self,cues,target,state,context):
        if type(state) is not MetabolicState or type(target) is not Frame or target.namespace!=self.namespace:raise ValueError("explicit target and budget")
        cues=tuple(cues)
        if not 1<=len(cues)<=8 or any(type(c) is not Cue or c.frame.namespace!=self.namespace for c in cues):raise ValueError("bounded acquired inputs")
        if len({c.frame for c in cues})!=len(cues) or len({c.source for c in cues})!=len(cues):raise ValueError("ambiguous or replayed input cues")
        by={c.frame:c.point for c in cues};before=self.digest();ceiling=state.ceiling()
        out={"status":"unknown","point":None,"topology_sha":before,"factual_authority":None,"memory_write_grant":False,"width_ceiling":ceiling}
        if target in by:return {**out,"status":"observed_input","point":by[target],"origin":"observed"}
        if not ceiling:return {**out,"status":"deferred_metabolic_budget"}
        candidates=[];active=set(self._active.values())
        for sha in sorted(active):
            a=self.historical(sha);s=a.signature
            if s.context!=context or s.target!=target or s.left==s.right or s.left not in by or s.right not in by:continue
            r=a.compose(by[s.left],by[s.right])
            if r["point"] is not None:candidates.append((a.cal_error,1,(sha,),r["point"],a.cal_upper))
        if ceiling>=512:
            for (p,q),proof in sorted(self._paths.items()):
                if p not in active or q not in active:continue
                a,b=self.historical(p),self.historical(q);sa,sb=a.signature,b.signature
                if sa.context!=context or sb.target!=target or sa.left==sa.right or sb.left==sb.right or sa.left not in by or sa.right not in by or sb.right not in by:continue
                x=a.compose(by[sa.left],by[sa.right])
                if x["point"] is None:continue
                y=b.compose(x["point"],by[sb.right])
                if y["point"] is not None:candidates.append((proof.error,2,(p,q),y["point"],proof.upper95))
        if not candidates:
            return {**out,"status":"unqualified_or_budget","origin":None}
        # Empirical calibration error (not metric distance or joules);
        # near-equal divergent predictions cause abstention.
        candidates.sort(key=lambda c:(c[0],c[1],c[2]))
        best=candidates[0]
        if len(candidates)>1:
            other=candidates[1]
            scale=self.historical(best[2][-1]).model.scale
            if other[0]-best[0]<=.02 and np.linalg.norm(np.asarray(best[3])-other[3])/scale>.12:
                return {**out,"status":"ambiguous_composition"}
        return {**out,"status":"candidate","point":best[3],"operators":best[2],"calibration_error":best[0],
                "calibration_upper95":best[4],"origin":"inferred","operations":best[1]}

    def snapshot(self):
        payload={"namespace":self.namespace,"operators":[[k,asdict(v)] for k,v in sorted(self._operators.items())],
                 "paths":[asdict(v) for _,v in sorted(self._paths.items())],
                 "digest":self.digest()}
        return _dump({"payload":payload,"checksum":_sha(payload)})

    @classmethod
    def restore(cls,blob):
        if type(blob) is not str or len(blob)>40_000_000:raise ValueError("bounded snapshot")
        root=json.loads(blob);p=root["payload"]
        if root["checksum"]!=_sha(p):raise ValueError("topology checksum")
        t=cls(p["namespace"])
        if len(p["operators"])>64 or len(p["paths"])>64:raise ValueError("snapshot capacity")
        def frame(d):return Frame(**d)
        def signature(d):return Signature(frame(d["left"]),frame(d["right"]),frame(d["target"]),d["context"],d["relation"])
        def local(d):
            b=np.asarray(d["basis"],dtype=float);m=np.asarray(d["center"],dtype=float);s=np.asarray(d["scales"],dtype=float)
            if (m.shape!=(64,) or b.ndim!=2 or b.shape[1]!=64 or not 1<=len(b)<=64 or s.shape!=(len(b),)
                or not all(np.isfinite(a).all() for a in (m,b,s)) or np.any(s<=0) or not np.allclose(b@b.T,np.eye(len(b)),atol=1e-8,rtol=0)
                or not np.isfinite(d["radius"]) or d["radius"]<=0 or d["residual_limit"]!=.15):raise ValueError("snapshot local geometry")
            return Local(tuple(m),tuple(map(tuple,b)),tuple(s),d["radius"],d["residual_limit"])
        def model(d):
            l,r=local(d["left"]),local(d["right"]);mode=d["mode"];w=np.asarray(d["weights"],dtype=float)
            k,j=len(l.scales),len(r.scales);n=1+k+j+(k*j if mode=="bilinear" else 0)
            if mode not in ("additive","bilinear") or w.shape!=(n,64) or not np.isfinite(w).all() or not np.isfinite(d["scale"]) or d["scale"]<=0:raise ValueError("snapshot model")
            return Model(l,r,mode,tuple(map(tuple,w)),d["scale"])
        for digest,d in p["operators"]:
            d=dict(d);d["signature"]=signature(d["signature"]);d["model"]=model(d["model"])
            d["groups"]=tuple(d["groups"]);d["sources"]=tuple(d["sources"]);o=Operator(**d)
            if (digest!=o.digest or digest in t._operators or o.signature.left.namespace!=t.namespace or not o.qualified
                or not 0<=o.cal_upper<=.25 or not np.isfinite(o.cal_error) or o.cal_error<0 or type(o.revision) is not int or o.revision<1
                or len(set(o.groups))!=len(o.groups) or len(set(o.sources))!=len(o.sources) or len(o.sources)!=8*len(o.groups)
                or t._groups.intersection(o.groups) or t._sources.intersection(o.sources)):raise ValueError("snapshot operator history")
            _hex(o.receipt)
            for s in o.sources:_hex(s)
            for g in o.groups:_text(g)
            t._operators[digest]=o;t._groups.update(o.groups);t._sources.update(o.sources)
        signatures={o.signature for o in t._operators.values()}
        for s in signatures:
            history=sorted((o.revision,k) for k,o in t._operators.items() if o.signature==s)
            if [r for r,k in history]!=list(range(1,len(history)+1)):raise ValueError("snapshot revision continuity")
            t._active[s]=history[-1][1]
        for d in p["paths"]:
            d=dict(d);d["groups"]=tuple(d["groups"]);d["sources"]=tuple(d["sources"]);v=PathProof(**d)
            a,b=t.historical(v.first),t.historical(v.second)
            if (a.signature.target!=b.signature.left or a.signature.context!=b.signature.context or not v.qualified
                or v.first==v.second or len(v.groups)!=v.n or len(v.sources)!=5*v.n
                or len(set(v.groups))!=v.n or len(set(v.sources))!=5*v.n or t._groups.intersection(v.groups) or t._sources.intersection(v.sources)
                or not 0<=v.pass_n<=v.n or abs(v.upper95-upper_binomial(v.n-v.pass_n,v.n))>1e-12
                or not np.isfinite(v.error) or v.error<0 or (v.first,v.second) in t._paths):raise ValueError("snapshot path proof")
            for s in v.sources:_hex(s)
            _hex(v.receipt)
            t._paths[(v.first,v.second)]=v;t._groups.update(v.groups);t._sources.update(v.sources)
        if t.digest()!=p["digest"]:raise ValueError("snapshot history digest")
        return t
