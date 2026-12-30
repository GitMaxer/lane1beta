"""Global semantic coordinate space, distinct from local microzone geometry.

Each chart has the SAME 64 pinned category coordinates but different observation
semantics. The first is the actual base chart, not 64 planar layers. Extra
coordinates MUST come from explicit observations, never vertex padding or a
projection of the base. Same-source modalities are not independent witnesses.
"""
from dataclasses import dataclass
import hashlib
import numpy as np
from ..vsa2_microzones.geometry import D, SCHEMA, frozen, real, basis, Geometry

CHARTS=('base','text','sensor','temporal','relation','provenance','analogy','continuity')
PIN=hashlib.sha256((SCHEMA+'|hmce2-global-v2|'+'|'.join(CHARTS)).encode()).hexdigest()


def digest(*parts):
    h=hashlib.sha256()
    for p in parts:
        b=p if isinstance(p,bytes) else str(p).encode();h.update(len(b).to_bytes(8,'big'));h.update(b)
    return h.hexdigest()


def pin(p):return type(p) is str and len(p)==64 and all(c in '0123456789abcdef' for c in p)


@dataclass(frozen=True,eq=False)
class State:
    values: np.ndarray
    known: np.ndarray
    receipts: tuple
    def __post_init__(self):
        x=real(self.values,(8,D)); k=np.asarray(self.known)
        if k.shape!=(8,D) or k.dtype!=np.bool_ or np.any(abs(x)>1) or np.any(x[~k]!=0):raise ValueError('bounded masked 8x64 observations')
        if type(self.receipts) is not tuple or len(self.receipts)!=8 or any((not pin(p) if k[i].any() else p is not None) for i,p in enumerate(self.receipts)):
            raise ValueError('observed charts require separate exact receipt pins')
        p=[p for p in self.receipts if p is not None]
        if len(set(p))!=len(p):raise ValueError('duplicate chart receipt (not independent coordinates)')
        object.__setattr__(self,'values',frozen(x,np.float32));object.__setattr__(self,'known',frozen(k,np.bool_))
    @property
    def base(self):return self.values[0],self.known[0]
    @property
    def sha(self):return digest(PIN,self.values.tobytes(),self.known.tobytes(),self.receipts)
    def lift(self,width):
        if type(width) is not int or width not in (64,256,512):raise ValueError('valid width')
        n=width//D
        return frozen(self.values[:n].reshape(-1),np.float32),frozen(self.known[:n].reshape(-1),np.bool_)
    def narrow(self,width):
        a,k=self.lift(width);n=width//D
        x=np.zeros((8,D));m=np.zeros((8,D),bool);x[:n]=a.reshape(n,D);m[:n]=k.reshape(n,D)
        return State(x,m,self.receipts[:n]+(None,)*(8-n))
    def payload(self,width):
        x,k=self.lift(width)
        return x.astype('<f4',copy=False).tobytes()+np.packbits(k,bitorder='little').tobytes()
    @classmethod
    def from_payload(cls,width,payload,receipts,*,schema_pin):
        if schema_pin!=PIN or type(width) is not int or width not in (64,256,512) or type(payload) is not bytes or len(payload)!=4*width+width//8:
            raise ValueError('exact schema, width and payload required')
        n=width//64;x=np.zeros((8,D));k=np.zeros((8,D),bool)
        x[:n]=np.frombuffer(payload[:4*width],dtype='<f4').reshape(n,D)
        k[:n]=np.unpackbits(np.frombuffer(payload[4*width:],dtype=np.uint8),bitorder='little').reshape(n,D).astype(bool)
        if type(receipts) is not tuple or len(receipts)!=n:raise ValueError('receipt width mismatch')
        return cls(x,k,receipts+(None,)*(8-n))


def observation(values,known,source):
    """Fixture/adapter helper; binds each actually available chart separately."""
    return State(values,known,tuple(digest(PIN,source,CHARTS[i],np.asarray(values[i],dtype='<f4').tobytes(),np.asarray(known[i],bool).tobytes()) if known[i].any() else None for i in range(8)))


def groups(rows):
    """Exact group-balanced examples; identical replay within a group is one row."""
    if not isinstance(rows,(list,tuple)) or not 1<=len(rows)<=4096:raise ValueError('bounded fit set')
    g={}
    for group,s in rows:
        if type(group) is not str or not group or len(group)>256 or type(s) is not State:raise ValueError('declared group and typed state')
        key=digest(s.values.tobytes(),s.known.tobytes())
        bucket=g.setdefault(group,{})
        if key not in bucket or s.sha<bucket[key].sha:bucket[key]=s
    for group in sorted(g):yield group,tuple(g[group][key] for key in sorted(g[group]))


def _average(states):
    k=np.stack([s.known for s in states]);n=k.sum(0)
    return np.stack([s.values for s in states]).sum(0)/np.maximum(1,n), n>0


@dataclass(frozen=True,eq=False)
class Prototype:
    identity:str
    state:State
    support:np.ndarray
    def __post_init__(self):
        n=np.asarray(self.support)
        if type(self.identity) is not str or not self.identity or len(self.identity)>256 or type(self.state) is not State or n.shape!=(8,D) or n.dtype.kind not in 'iu' or np.any(n<0) or np.any(n>4096) or np.any(n[self.state.known]<1):raise ValueError('invalid candidate prototype')
        object.__setattr__(self,'support',frozen(n,np.int16))


def fit(identity,rows,*,min_groups=2):
    if type(identity) is not str or not identity or type(min_groups) is not int or not 1<=min_groups<=4096:raise ValueError('identity/groups')
    gs=list(groups(rows)); avg, masks=zip(*[_average(ss) for _,ss in gs]);n=np.stack(masks).sum(0);k=n>=min_groups
    x=np.stack(avg).sum(0)/np.maximum(1,n);x[~k]=0
    s=observation(np.clip(x,-1,1),k,digest('prototype',identity,tuple((g,tuple(s.sha for s in ss)) for g,ss in gs)))
    return Prototype(identity,s,frozen(n,np.int16))


@dataclass(frozen=True)
class Route:
    width:int
    candidate:str|None
    status:str
    hits:tuple
    coarse_count:int
    fine_count:int
    reason:str
    @property
    def execution_permitted(self):return False


class Bank:
    def __init__(self,prototypes,metric=None):
        if not isinstance(prototypes,(list,tuple)) or not 1<=len(prototypes)<=4096 or any(type(p) is not Prototype for p in prototypes) or len({p.identity for p in prototypes})!=len(prototypes):raise ValueError('bounded distinct prototypes')
        self.prototypes=tuple(prototypes);self.ids=tuple(p.identity for p in prototypes)
        self.values=frozen(np.stack([p.state.values for p in prototypes]),np.float32);self.known=frozen(np.stack([p.state.known for p in prototypes]),np.bool_)
        self.metric=metric;self.local={}
        if metric is not None:
            if type(metric) is not Metric:raise TypeError('exact learned metric')
            for w in (256,512):
                zs=[metric.encode(LocalZones.from_state(p.state.narrow(w),metric.spec.vertices)) for p in prototypes]
                self.local[w]=(np.stack([z[0] for z in zs]),np.stack([z[1] for z in zs]))
    def _rank(self,s,width,*,min_coverage,min_cells,margin,max_score):
        n=width//D;q=s.known[:n];overlap=self.known[:,:n]&q[None];nn=overlap.sum((1,2));coverage=nn/max(1,int(q.sum()))
        residual=(np.square(self.values[:,:n]-s.values[None,:n])*overlap).sum((1,2))/np.maximum(nn,1)
        score=residual+1-coverage
        if width in self.local:
            z,km=self.metric.encode(LocalZones.from_state(s.narrow(width),self.metric.spec.vertices));v,k=self.local[width];m=k&km;count=m.sum(1)
            score+=.05*(np.square(v-z[None]).sum(2)*m).sum(1)/np.maximum(1,count)
        hits=tuple(sorted(((self.ids[i],float(score[i]),float(coverage[i]),int(nn[i])) for i in range(len(self.ids)) if nn[i]),key=lambda v:(v[1],v[0])))
        if not hits:return None,'no_overlap',hits
        h=hits[0];delta=hits[1][1]-h[1] if len(hits)>1 else float('inf')
        status='candidate_only' if h[2]>=min_coverage and h[3]>=min_cells and h[1]<=max_score and delta>margin else 'abstain'
        return h[0] if status=='candidate_only' else None,status,hits
    def route(self,s,mode='adaptive',*,min_coverage=.5,min_cells=2,margin=.01,max_score=.4,fine_threshold=4):
        if type(s) is not State or mode not in ('64','256','512','adaptive') or type(fine_threshold) is not int or not 1<=fine_threshold<=256 or type(min_cells) is not int or not 1<=min_cells<=512 or any(type(v) not in (int,float) or not np.isfinite(v) or not 0<=v<=1 for v in (min_coverage,margin,max_score)):raise ValueError('route policy')
        w=256 if mode=='adaptive' else int(mode);n=len(self.ids)
        kwargs=dict(min_coverage=min_coverage,min_cells=min_cells,margin=margin,max_score=max_score)
        cand,status,hits=self._rank(s,w,**kwargs);coarse=n if w!=512 else 0;fine=n if w==512 else 0;reason='explicit'
        if mode=='adaptive':
            extra=int(s.known[4:].sum())
            if extra and (cand is None or extra>=fine_threshold):
                w=512;cand,status,hits=self._rank(s,w,**kwargs);fine=n;reason='extra_observed_context_or_ambiguity'
            else:reason='no_or_low_fine_evidence'
        return Route(w,cand,status,hits,coarse,fine,reason)
    def recall(self,r):
        if type(r) is not Route or r.candidate is None:return None
        return self.prototypes[self.ids.index(r.candidate)].state.narrow(r.width)


@dataclass(frozen=True,eq=False)
class LocalZones:
    """Sidecar simplex occupancy. Never part of global lift width."""
    spec:Geometry
    occupancy:np.ndarray
    known:np.ndarray
    def __post_init__(self):
        a=real(self.occupancy,(D,self.spec.vertices));k=np.asarray(self.known)
        if k.shape!=(D,) or k.dtype!=np.bool_ or np.any(a<0) or np.any(a>1) or np.any(a[~k]!=0) or not np.allclose(a[k].sum(1),1.,atol=1e-8,rtol=0):raise ValueError('local zones')
        object.__setattr__(self,'occupancy',frozen(a,np.float64));object.__setattr__(self,'known',frozen(k,np.bool_))
    @classmethod
    def from_state(cls,s,k=3):
        # Distinct operational view scores, not independent factual votes. No
        # ordinal level fabricated from a sign; native levels remain absent.
        spec=Geometry(k);a=np.zeros((D,k));m=s.known[1:].any(0)
        for j in np.flatnonzero(m):
            v=(s.values[1:,j][s.known[1:,j]]+1)*(k-1)/2
            lo=np.floor(v).astype(int);hi=np.minimum(lo+1,k-1);f=v-lo
            np.add.at(a[j],lo,1-f);np.add.at(a[j],hi,f);a[j]/=len(v)
        return cls(spec,a,m)


@dataclass(frozen=True,eq=False)
class Metric:
    """Per-category group-fit contrast basis. Version pin includes weights."""
    spec:Geometry
    rotation:np.ndarray
    scales:np.ndarray
    support:np.ndarray
    version:str
    def encode(self,z):
        if z.spec!=self.spec:raise ValueError('metric schema')
        b,_=basis(z.spec);c=z.occupancy@b
        return frozen(np.einsum('di,dij->dj',c,self.rotation)*self.scales,np.float64),z.known
    def distance(self,a,b):
        x,ka=self.encode(a);y,kb=self.encode(b);m=ka&kb
        if not m.any():return None
        return float(np.mean(np.square(x[m]-y[m]).sum(1)))
    def decode(self,c,known):
        b,_=basis(self.spec);v=np.einsum('di,dji->dj',c/self.scales,self.rotation)@b.T+1/self.spec.vertices
        v[~known]=0;v=np.clip(v,0,1);v[known]/=v[known].sum(1,keepdims=True)
        return LocalZones(self.spec,v,known)


def learn_metric(rows,*,vertices=3,min_groups=4):
    if type(min_groups) is not int or not 1<=min_groups<=4096:raise ValueError('bounded metric support')
    gs=list(groups(rows));spec=Geometry(vertices);b,_=basis(spec);n=vertices-1
    rotation=np.tile(np.eye(n),(D,1,1));scales=np.ones((D,n));support=np.zeros(D,np.int16)
    zs=[]
    for _,ss in gs:
        local=[LocalZones.from_state(s,vertices) for s in ss];m=np.stack([z.known for z in local]);cnt=m.sum(0);x=np.stack([z.occupancy for z in local]).sum(0)/np.maximum(1,cnt[:,None]);zs.append((x@b,cnt>0))
    for j in range(D):
        a=np.array([v[j] for v,k in zs if k[j]]);support[j]=len(a)
        if len(a)<min_groups:continue
        c=a-a.mean(0);cov=c.T@c/max(1,len(a)-1)+np.diag(np.linspace(1e-7,1e-8,n))
        eig,rot=np.linalg.eigh(cov);i=np.argsort(eig)[::-1];eig,rot=eig[i],rot[:,i]
        for col in range(n):
            if rot[np.argmax(abs(rot[:,col])),col]<0:rot[:,col]*=-1
        # Bounded positive whitening with additive prior; no unstable nullspace amplification.
        scale=np.clip(np.sqrt((eig.mean()+.02)/(eig+.02)),.5,2.)
        rotation[j]=rot;scales[j]=scale
    ver=digest(PIN,vertices,rotation.tobytes(),scales.tobytes(),support.tobytes(),tuple((g,tuple(s.sha for s in ss)) for g,ss in gs))
    return Metric(spec,frozen(rotation,np.float64),frozen(scales,np.float64),frozen(support,np.int16),ver)
