"""Detached immutable three-role codec. No factual or runtime authority."""
from dataclasses import dataclass
from hashlib import sha256
import json
import numpy as np
import torch

VERSION="purple.gamma-scale.v1"
ROLES=("agent","action","object")
BINS=20
SLOTS=6
D=64
NBYTES=SLOTS*BINS*D
MAX_EVIDENCE=4096


def _wire(x):
    return json.dumps(x,sort_keys=True,separators=(",",":"),allow_nan=False).encode()


def _hex(p):
    if type(p) is not str or len(p)!=64 or any(c not in "0123456789abcdef" for c in p):
        raise ValueError("canonical SHA256")
    return p


def _group(g):
    if type(g) is not str or not 1<=len(g)<=256:raise ValueError("bounded source group")
    return g


def _vectors(x):
    a=np.asarray(x)
    if a.shape!=(3,D) or a.dtype.kind not in "fiu" or not np.isfinite(a).all():
        raise ValueError("three finite role vectors")
    a=np.asarray(a,dtype="<f4")
    if not np.allclose(np.linalg.norm(a.astype(float),axis=1),1.,atol=1e-5,rtol=0.):
        raise ValueError("normalized independently observed role views")
    return a


def _point_pin(a):
    return sha256(_vectors(a).tobytes()).hexdigest()


@dataclass(frozen=True)
class CalibrationWitness:
    source_sha:str
    group:str
    vectors:tuple
    origin:str="observed"
    def __post_init__(self):
        _hex(self.source_sha);_group(self.group)
        if self.origin!="observed":raise ValueError("observed calibration required")
        a=_vectors(self.vectors)
        object.__setattr__(self,"vectors",tuple(tuple(map(float,v)) for v in a))


@dataclass(frozen=True)
class RoleScalePlan:
    scales:tuple
    evidence:tuple
    def __post_init__(self):
        if type(self.scales) is not tuple or len(self.scales)!=3 or any(type(x) is not float or not .12<=x<=.5 for x in self.scales):
            raise ValueError("fixed bounded per-role scales")
        if type(self.evidence) is not tuple or not 8<=len(self.evidence)<=MAX_EVIDENCE:
            raise ValueError("independent calibration support")
        sources=set();groups=set()
        for row in self.evidence:
            if type(row) is not tuple or len(row)!=3:raise ValueError("calibration receipt")
            s,g,p=row;_hex(s);_group(g);_hex(p)
            if s in sources or g in groups:raise ValueError("duplicate calibration receipt")
            sources.add(s);groups.add(g)
        if tuple(sorted(self.evidence))!=self.evidence:raise ValueError("noncanonical evidence order")
    @classmethod
    def fit(cls,rows):
        if type(rows) not in (tuple,list) or not 8<=len(rows)<=MAX_EVIDENCE or any(type(r) is not CalibrationWitness for r in rows):
            raise ValueError("bounded independent calibration")
        scales=np.clip(1.10*np.max(np.abs(np.stack([_vectors(r.vectors) for r in rows])).astype(float),axis=(0,2)),.12,.5)
        evidence=tuple(sorted((r.source_sha,r.group,_point_pin(r.vectors)) for r in rows))
        return cls(tuple(map(float,scales)),evidence)
    def payload(self):
        return dict(version=VERSION,roles=ROLES,bins=BINS,slots=SLOTS,d=D,
                    scales=self.scales,evidence=self.evidence)
    def digest(self):return sha256(_wire(self.payload())).hexdigest()
    def snapshot(self):return _wire(dict(payload=self.payload(),sha256=self.digest()))
    @classmethod
    def restore(cls,blob):
        if type(blob) is not bytes or len(blob)>2<<20:raise ValueError("bounded plan snapshot")
        doc=json.loads(blob);p=doc["payload"]
        if set(doc)!={"payload","sha256"} or set(p)!={"version","roles","bins","slots","d","scales","evidence"}:
            raise ValueError("plan fields")
        if p["version"]!=VERSION or p["roles"]!=list(ROLES) or p["bins"]!=BINS or p["slots"]!=SLOTS or p["d"]!=D:
            raise ValueError("role/slot schema")
        obj=cls(tuple(p["scales"]),tuple(tuple(r) for r in p["evidence"]))
        if obj.snapshot()!=blob:raise ValueError("noncanonical/checksum plan")
        return obj


@dataclass(frozen=True)
class Encoded:
    status:str
    data:bytes|None
    plan_sha:str
    source_sha:str
    point_sha:str
    clipped:int
    events:int
    execution_permitted:bool=False


@dataclass(frozen=True)
class Decoded:
    status:str
    vectors:tuple|None
    available:tuple
    plan_sha:str
    execution_permitted:bool=False


def _raster(v,scales):
    # Same float32 round/clamp arithmetic as native codec; one vectorized
    # scatter rather than separate allocation/dispatch per role.
    x=torch.from_numpy(_vectors(v).copy())
    sc=torch.tensor(scales,dtype=torch.float32)[:,None]
    clipped=int((x.abs()>sc).sum())
    delay=torch.round((1-torch.clamp(x,min=-sc,max=sc)/sc)*.5*(BINS-1)).long()
    t=delay+torch.arange(3)[:,None]*BINS
    raster=torch.zeros((SLOTS*BINS,D),dtype=torch.uint8)
    raster[t,torch.arange(D)[None,:].expand_as(t)]=1
    return raster.numpy().tobytes(),clipped


def encode(plan,v,source_sha,*,expected_plan):
    if type(plan) is not RoleScalePlan or plan.digest()!=expected_plan:raise ValueError("stale role scale plan")
    _hex(source_sha);p=_point_pin(v);r,clipped=_raster(v,plan.scales)
    if clipped>0.01*3*D:return Encoded("out_of_support",None,plan.digest(),source_sha,p,clipped,0)
    return Encoded("candidate",r,plan.digest(),source_sha,p,clipped,3*D)


def decode(plan,data,*,expected_plan):
    if type(plan) is not RoleScalePlan or plan.digest()!=expected_plan:raise ValueError("stale role scale plan")
    if type(data) is not bytes or len(data)!=NBYTES:raise ValueError("bounded raster bytes")
    r=np.frombuffer(data,dtype=np.uint8).reshape(SLOTS,BINS,D)
    if np.any(r>1) or np.any(r[3:]):return Decoded("invalid_raster",None,(0,0,0),plan.digest())
    cnt=r[:3].sum(1);available=(cnt>0).sum(1)
    av=tuple(map(int,available))
    if np.any(cnt>1):return Decoded("duplicate_event",None,av,plan.digest())
    if np.min(available)<.75*D:return Decoded("insufficient_events",None,av,plan.digest())
    t=torch.from_numpy(np.argmax(r[:3],axis=1).copy()).float()
    sc=torch.tensor(plan.scales,dtype=torch.float32)[:,None]
    values=sc*(1-2*t/(BINS-1))
    values=torch.where(torch.from_numpy((cnt>0).copy()),values,torch.zeros_like(values))
    return Decoded("candidate",tuple(tuple(map(float,z)) for z in values.numpy()),av,plan.digest())
