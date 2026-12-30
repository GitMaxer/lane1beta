"""Target-free source-local first-read bridge proposal. Detached, owner-bound.

No target labels, output IDs, projector W, logits, teachers, or native writes.
Only genuine observed source bytes, exact selected q/row and 516D event read.
"""
from dataclasses import dataclass
import hashlib,math
import numpy as np
from g12_source_panel import parse

GAIN=.5; CAP=.25; CAL_MIN=.02; CAL_Q=.90; USE_Q=.985; EPS=1e-8

def require(v,m):
    if not v:raise ValueError(m)
def sha(v):return hashlib.sha256(v.tobytes()).hexdigest()
def route(raw):
    r=parse(raw);return (r.refs,r.role,r.facet)if r else None
def unit(x):
    n=np.linalg.norm(x.astype(np.float64));return x.astype(np.float64)/n if n>EPS else None
def vec(x,n):return isinstance(x,np.ndarray)and x.dtype==np.float32 and x.shape==(n,)and np.isfinite(x).all()
def norm(x):return float(np.linalg.norm(x.astype(np.float64)))
def chord(x,y):
    a,b=unit(x),unit(y);return float(np.linalg.norm(a-b))if a is not None and b is not None else None
def cos(x,y):
    a,b=unit(x),unit(y);return float(np.dot(a,b))if a is not None and b is not None else -1.
def angle(x,y):return float(np.arccos(np.clip(cos(x,y),-1,1)))
def seed_of(*parts):return int.from_bytes(hashlib.sha256(b'\0'.join(z if isinstance(z,bytes)else str(z).encode()for z in parts)).digest()[:8],'big')
def _frozen(x):
    y=x.copy();y.setflags(write=False);return y

def eligible(read):
    return (vec(read,516)and norm(read)>EPS and all(norm(read[a:b])>EPS for a,b in ((0,64),(64,128),(128,384),(384,512)))and
            np.all(read[128:384]>=0)and cos(read[:64],read[64:128])>1-1e-6)

@dataclass(frozen=True)
class Observation:
    raw:bytes
    owner:str
    row:int
    q:np.ndarray
    read:np.ndarray
    eventful:bool
    def __post_init__(self):
        require(type(self.raw)is bytes and isinstance(self.owner,str)and self.owner and type(self.row)is int and self.row>=-1 and vec(self.q,64)and vec(self.read,516),'strict witnessed native shapes')
        object.__setattr__(self,'q',_frozen(self.q));object.__setattr__(self,'read',_frozen(self.read))

@dataclass(frozen=True)
class Pair:
    prior:Observation
    current:Observation
    def __post_init__(self):
        a,b=self.prior,self.current
        require(a.raw==b.raw and route(a.raw)is not None and a.row==b.row>=0 and np.array_equal(a.q,b.q)and a.eventful and b.eventful and eligible(a.read)and eligible(b.read),'actual same-source eventful stable selected q+row pair')

@dataclass(frozen=True)
class Chart:
    key:tuple
    owner:str
    fit_raw_sha:str
    fit_q:np.ndarray
    fit_row:int
    delta_u:np.ndarray
    delta_b:np.ndarray


def fit(pair):
    p,c=pair.prior,pair.current;k=route(c.raw)
    require(parse(c.raw).template==0,'fit only TRAIN template0 witness')
    return Chart(k,c.owner,hashlib.sha256(c.raw).hexdigest(),_frozen(c.q),c.row,_frozen(unit(p.read[:64])-unit(c.read[:64])),_frozen(unit(p.read[128:384])-unit(c.read[128:384])))


def _move(x,d,limit=CAP,positive=False,match=None):
    v=unit(x);require(v is not None,'nonzero observed native block')
    t=v+GAIN*d
    if positive:t=np.maximum(t,0.)
    nt=np.linalg.norm(t)
    if nt<EPS:return None,0.
    t/=nt;co=float(np.clip(v@t,-1,1));t=t-co*v;tn=np.linalg.norm(t)
    a=min(limit,math.acos(co))if match is None else match
    if a<1e-9:return x.copy(),0.
    if tn<EPS:return None,a
    direction=math.cos(a)*v+math.sin(a)*t/tn
    if positive and np.min(direction)<-1e-10:return None,a
    if positive:direction=np.maximum(direction,0.);direction/=np.linalg.norm(direction)
    return (direction*norm(x)).astype(np.float32),a


def _match_sham(x,theta,rng,positive):
    if theta<1e-9:return x.copy()
    v=unit(x);require(v is not None,'real nonzero sham block')
    for _ in range(64 if positive else 1):
        t=v[rng.permutation(len(v))]if positive else rng.standard_normal(len(v));t=t-v*float(t@v);n=np.linalg.norm(t)
        if n<EPS:continue
        z=math.cos(theta)*v+math.sin(theta)*t/n
        if positive and np.min(z)<-1e-10:continue
        if positive:z=np.maximum(z,0.);z/=np.linalg.norm(z)
        return (z*norm(x)).astype(np.float32)
    return None


def _assemble(x,u,b):
    if u is None or b is None:return None
    z=x.copy();z[:64]=u;z[64:128]=(unit(u)*norm(x[64:128])).astype(np.float32);z[128:384]=b
    require(np.array_equal(z[384:],x[384:])and np.all(z[128:384]>=0),'fixed actual population/rate evidence and positive binding')
    for a,c in ((0,64),(64,128),(128,384),(384,512),(512,516)):
        require(abs(norm(z[a:c])-norm(x[a:c]))<=2e-6,'per actual block norm preserved')
    return z


def proposals(observation,chart,charts,seed):
    x=observation.read
    if not observation.eventful or not eligible(x):return None,'native_event_or_block_unavailable'
    if observation.owner!=chart.owner or route(observation.raw)!=chart.key:return None,'owner_or_source_mismatch'
    u,au=_move(x[:64],chart.delta_u);b,ab=_move(x[128:384],chart.delta_b,positive=True);z=_assemble(x,u,b)
    if z is None:return None,'candidate_invalid'
    rng=np.random.default_rng(seed_of(seed,observation.raw,b'angle-sham'))
    su=_match_sham(x[:64],au,rng,False);sb=_match_sham(x[128:384],ab,rng,True);sham=_assemble(x,su,sb)
    if sham is None:return None,'matched_positive_angle_sham_unavailable'
    # Deterministic disjoint source refs/like role & facet; no target, no
    # nearest-old oracle. Exact actual current read positivity only.
    other=[c for k,c in charts.items()if k[1:]==chart.key[1:]and set(k[0]).isdisjoint(chart.key[0])and c.owner==chart.owner]
    other.sort(key=lambda c:seed_of(seed,observation.raw,repr(c.key)))
    deranged=None;dk=None
    for c in other:
        du,_=_move(x[:64],c.delta_u,match=au);db,_=_move(x[128:384],c.delta_b,positive=True,match=ab);deranged=_assemble(x,du,db)
        if deranged is not None:dk=c.key;break
    if deranged is None:return None,'matched_deranged_residual_unavailable'
    for y in (sham,deranged):
        for a,c in ((0,64),(64,128),(128,384)):
            require(abs(angle(z[a:c],x[a:c])-angle(y[a:c],x[a:c]))<2e-5,'exact matched per-block angle')
    return dict(candidate=z,angle_sham=sham,deranged=deranged,angle_u=au,angle_binding=ab,deranged_source=dk),None


def calibrate(pair,chart,charts,seed):
    c=pair.current
    require(parse(c.raw).template==1 and hashlib.sha256(c.raw).hexdigest()!=chart.fit_raw_sha,'CAL only different TRAIN template1 source')
    if cos(c.q,chart.fit_q)<CAL_Q:return dict(qualified=False,reason='fit_query_neighborhood_unavailable')
    out,why=proposals(c,chart,charts,seed)
    if out is None:return dict(qualified=False,reason=why)
    ds={k:chord(out[k],pair.prior.read)for k in ('candidate','angle_sham','deranged')};ds['stock']=chord(c.read,pair.prior.read)
    ok=all(ds[z]-ds['candidate']>=CAL_MIN for z in ('stock','angle_sham','deranged'))
    return dict(qualified=ok,reason='qualified_mechanical_CAL'if ok else'CAL_gain_not_specific',distances=ds,angle_u=out['angle_u'],angle_binding=out['angle_binding'],deranged_source=out['deranged_source'])


def apply(observation,charts,calibrations,seed):
    k=route(observation.raw);fallback=dict(candidate=observation.read.copy(),angle_sham=observation.read.copy(),deranged=observation.read.copy(),angle_u=0.,angle_binding=0.,deranged_source=None)
    if k not in charts:return fallback,'unseen_source_route'
    row=calibrations.get(k)
    if row is None or not row[0]['qualified']:return fallback,'local_CAL_unqualified'
    c=charts[k];cal=row[1];q=observation.q
    if observation.owner!=c.owner:return fallback,'stale_owner'
    if not observation.eventful or not eligible(observation.read):return fallback,'native_event_or_block_unavailable'
    if not ((observation.row==c.fit_row and cos(q,c.fit_q)>=USE_Q)or(observation.row==cal.row and cos(q,cal.q)>=USE_Q)):return fallback,'no_witnessed_native_row_and_query_anchor'
    out,why=proposals(observation,c,charts,seed)
    return (out,'admitted_detached')if out is not None else(fallback,why)
