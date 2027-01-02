"""Detached direct-prefix geometry of explicitly supplied typed lineage strings.

No entity embedding table or graph traversal. Numeric compatibility from
fixed-width codes is not HKB authority and rank-step scores are not phylogenetic
branch lengths. Different source prefixes receive deterministic hash directions.
"""
from dataclasses import dataclass
import hashlib,math
import numpy as np

RANKS=('d__','p__','c__','o__','f__','g__','s__')
WIDTHS=(16,64,256)
GEOMETRY_MODES=('hyperbolic_nested_add','hyperbolic_nested_rotor','mixed_rotor_slots')
CONTROL_MODES=('euclidean_prefix_sum','euclidean_rank_slots','euclidean_nested_rotor')
MODES=GEOMETRY_MODES+CONTROL_MODES
VARIANTS={m:(.5,.9,1.3) for m in MODES};VARIANTS.update(euclidean_prefix_sum=(.85,1.,1.15),euclidean_rank_slots=(0.,.1,1.))
META_WIDTH=16


def checked_prefix(lineage):
    p=tuple(lineage)
    if not 1<=len(p)<=7 or any(not isinstance(s,str) or not s.startswith(r) or len(s)<=3 or ';' in s or '\t' in s or '\n' in s for s,r in zip(p,RANKS)):raise ValueError('invalid explicit typed prefix')
    return p


def lcp(a,b):
    """Direct comparison of supplied strings, no graph paths."""
    a=checked_prefix(a);b=checked_prefix(b);n=0
    for x,y in zip(a,b):
        if x!=y:break
        n+=1
    return n


def rank_steps(a,b):return len(a)+len(b)-2*lcp(a,b)


def _direction(prefix,width,seed,tag):
    # Reproducible signed bit direction of an explicit prefix, no learned keys.
    raw=hashlib.sha256(b'GEO11:direction:v1\0'+str(seed).encode()+b'\0'+tag.encode()+b'\0'+';'.join(prefix).encode('utf-8')).digest()
    if width>256:raise ValueError('unsupported direction width')
    a=(2*np.unpackbits(np.frombuffer(raw,dtype=np.uint8))[:width].astype(np.float64)-1)/math.sqrt(width)
    return np.frombuffer(a.tobytes(),dtype=np.float64)


def _slots(width):
    if width<7:raise ValueError('seven rank slots require at least seven coordinates')
    sizes=[width//7+(i<width%7) for i in range(7)];return np.cumsum([0]+sizes)


def _slot_code(prefix,width,seed,weights):
    z=np.zeros(width);edges=_slots(width)
    for i in range(len(prefix)):
        left,right=edges[i:i+2];z[left:right]=math.sqrt(weights[i])*_direction(prefix[:i+1],right-left,seed,'rank-slot')
    return z


def _sum_code(prefix,width,seed,trend):
    z=np.zeros(width)
    for i in range(len(prefix)):z+=trend**i*_direction(prefix[:i+1],width,seed,'prefix-sum')
    return z


def _nested(prefix,width,seed,scale,*,rotor):
    u=_direction(prefix[:1],width,seed,'nested').copy()
    # The next local angle is proportional to the prior depth's exponential
    # decay, so nearby branches have nested cones. Rank count is radial depth.
    for i in range(1,len(prefix)):
        h=_direction(prefix[:i+1],width,seed,'nested');theta=math.sqrt(2)*math.exp(-scale*i)
        if rotor:
            v=h-u*np.dot(u,h);nv=np.linalg.norm(v)
            if nv<1e-12:
                # Explicit deterministic orthogonal fallback, not a random
                # unreported perturbation. Least-aligned coordinate axis.
                v=np.zeros(width);v[np.argmin(np.abs(u))]=1.;v-=u*np.dot(u,v);nv=np.linalg.norm(v)
                if nv<1e-12:raise ValueError('no local tangent direction')
            v/=nv;u=math.cos(theta)*u+math.sin(theta)*v
        else:u=u+theta*h
        u/=np.linalg.norm(u)
    return (scale*len(prefix))*u


def _hyp_distance(x,y):
    rx=np.linalg.norm(x,axis=1);ry=np.linalg.norm(y,axis=1)
    if np.any(rx>12.) or np.any(ry>12.):raise ValueError('outside declared radial range')
    ux=np.divide(x,rx[:,None],out=np.zeros_like(x),where=rx[:,None]>0);uy=np.divide(y,ry[:,None],out=np.zeros_like(y),where=ry[:,None]>0)
    # cosh(rx-ry)+sinh(rx)sinh(ry)*(1-cos angle), stable near shared orientation.
    angular=.5*np.sum((ux-uy)**2,axis=1);z=np.cosh(rx-ry)+np.sinh(rx)*np.sinh(ry)*angular
    d=np.arccosh(np.maximum(z,1.));d[np.all(x==y,axis=1)]=0.;return d


def _checked_codes(x,y,width):
    a=np.asarray(x,dtype=np.float64);b=np.asarray(y,dtype=np.float64)
    if a.ndim!=2 or a.shape!=b.shape or a.shape[1]!=width or not np.isfinite(a).all() or not np.isfinite(b).all():raise ValueError('bad code batch')
    if np.any(np.abs(a)>1e4) or np.any(np.abs(b)>1e4):raise ValueError('bad code magnitude')
    return a,b


def _positive_scale(x,target):
    den=float(x@x);return max(float(x@target)/den,0.) if den>1e-16 else 0.


def _positive_ridge(x,y,lam):
    # Deterministic nonnegative ridge around unit rank-step weights. Only FIT
    # rows, no learned per-prefix or per-entity coordinates.
    n=len(x);p=x.shape[1];pen=lam*n;gram=x.T@x+pen*np.eye(p);rhs=x.T@y+pen;w=np.ones(p)
    for _ in range(150):
        old=w.copy()
        for j in range(p):
            if gram[j,j]>1e-16:w[j]=max((rhs[j]-(gram[j]@w-gram[j,j]*w[j]))/gram[j,j],0.)
            else:w[j]=0.
        if np.max(np.abs(w-old))<1e-12:break
    return w


@dataclass(frozen=True,eq=False)
class LineageGeometry:
    mode:str
    variant:float
    width:int
    seed:int
    metadata:np.ndarray
    fit_digest:str

    def __post_init__(self):
        if self.mode not in MODES or self.variant not in VARIANTS[self.mode] or self.width not in WIDTHS or not isinstance(self.seed,int):raise ValueError('unsupported chart')
        m=np.asarray(self.metadata,dtype=np.float64)
        if m.shape!=(META_WIDTH,) or not np.isfinite(m).all() or np.any(m<0) or np.any(m[:9]>100):raise ValueError('invalid metadata')
        if not isinstance(self.fit_digest,str) or len(self.fit_digest)!=64 or any(c not in '0123456789abcdef' for c in self.fit_digest):raise ValueError('invalid fit digest')
        object.__setattr__(self,'metadata',np.frombuffer(m.tobytes(),dtype=np.float64))

    @property
    def code_numeric_bytes(self):return self.width*8

    @property
    def metadata_numeric_bytes(self):return self.metadata.nbytes

    @property
    def state_digest(self):
        h=hashlib.sha256(b'GEO11:chart:v1\0'+f'{self.mode}:{self.variant}:{self.width}:{self.seed}:{self.fit_digest}'.encode());h.update(np.asarray(self.metadata,dtype='<f8').tobytes());return h.hexdigest()

    def encode(self,lineage):
        p=checked_prefix(lineage);m=self.mode;w=self.width;seed=self.seed;v=self.variant
        if m=='euclidean_prefix_sum':return _sum_code(p,w,seed,v)
        if m=='euclidean_rank_slots':return _slot_code(p,w,seed,self.metadata[2:9])
        if m=='mixed_rotor_slots':return np.r_[_nested(p,w//2,seed,v,rotor=True),_slot_code(p,w-w//2,seed,np.ones(7))]
        return _nested(p,w,seed,v,rotor=m!='hyperbolic_nested_add')

    def encode_many(self,prefixes):
        # Caller supplied direct prefixes only. No hidden persistent bank.
        return np.stack([self.encode(p) for p in prefixes])

    def raw_factors(self,left,right):
        x,y=_checked_codes(left,right,self.width);m=self.mode
        if m in ('euclidean_prefix_sum','euclidean_rank_slots'):return np.sum((x-y)**2,axis=1)[:,None]
        if m=='euclidean_nested_rotor':return np.linalg.norm(x-y,axis=1)[:,None]
        if m=='mixed_rotor_slots':
            h=self.width//2;return np.c_[_hyp_distance(x[:,:h],y[:,:h]),np.sum((x[:,h:]-y[:,h:])**2,axis=1)]
        return _hyp_distance(x,y)[:,None]

    def score_distance(self,left,right):
        x=self.raw_factors(left,right);return x@self.metadata[:x.shape[1]]


def pair_arrays(model,pairs):
    unique=sorted({p for a,b in pairs for p in (a,b)});bank=model.encode_many(unique);index={p:i for i,p in enumerate(unique)}
    return bank[[index[a] for a,b in pairs]],bank[[index[b] for a,b in pairs]]


def fit_chart(pairs,mode,variant,width,seed,fit_digest):
    if not pairs:raise ValueError('empty FIT inventory')
    meta=np.zeros(META_WIDTH);meta[:9]=1.;m=LineageGeometry(mode,variant,width,seed,meta,fit_digest)
    y=np.asarray([rank_steps(a,b) for a,b in pairs],dtype=np.float64);x,z=pair_arrays(m,pairs)
    if not np.any(y>0):raise ValueError('no nontrivial FIT metric pairs')
    if mode=='euclidean_rank_slots' and variant>0:
        bounds=_slots(width);features=np.stack([np.sum((x[:,a:b]-z[:,a:b])**2,axis=1) for a,b in zip(bounds[:-1],bounds[1:])],axis=1);meta[2:9]=_positive_ridge(features,y,variant);meta[0]=1.
    else:
        raw=m.raw_factors(x,z)
        if raw.shape[1]==2:meta[:2]=_positive_ridge(raw,y,0.)
        else:meta[0]=_positive_scale(raw[:,0],y)
    return LineageGeometry(mode,variant,width,seed,meta,fit_digest)


def prefix_fingerprint(prefix):
    p=checked_prefix(prefix);h=hashlib.sha256(b'GEO11:prefix-fingerprint:v1\0'+';'.join(p).encode('utf-8')).digest();v=int.from_bytes(h[:8],'little');return v or 1


def audit_fingerprints(lineages):
    seen={};collisions=[]
    for lineage in lineages:
        p=checked_prefix(lineage)
        for i in range(1,len(p)+1):
            q=p[:i];h=prefix_fingerprint(q)
            if h in seen and seen[h]!=q:collisions.append(h)
            else:seen[h]=q
    if collisions:raise ValueError('fingerprint collision in supplied direct source universe')
    return len(seen)


def fingerprint_code(prefix,width):
    p=checked_prefix(prefix)
    if width not in WIDTHS:raise ValueError('unsupported fingerprint allocation')
    z=np.zeros(width,dtype=np.uint64)
    for i in range(len(p)):z[i]=prefix_fingerprint(p[:i+1])
    return z


def fingerprint_distance(x,y):
    a=np.asarray(x);b=np.asarray(y)
    if a.dtype!=np.uint64 or b.dtype!=np.uint64 or a.shape!=b.shape or a.ndim!=2 or a.shape[1] not in WIDTHS:raise ValueError('invalid fingerprint batch')
    if np.any(a[:,7:]!=0) or np.any(b[:,7:]!=0):raise ValueError('unexpected padding')
    na=np.sum(a[:,:7]!=0,axis=1);nb=np.sum(b[:,:7]!=0,axis=1)
    if np.any(na<1) or np.any(nb<1) or np.any((a[:,:7]!=0)!=(np.arange(7)[None,:]<na[:,None])) or np.any((b[:,:7]!=0)!=(np.arange(7)[None,:]<nb[:,None])):raise ValueError('invalid direct prefix fingerprint')
    common=np.sum(np.logical_and.accumulate((a[:,:7]==b[:,:7])&(a[:,:7]!=0),axis=1),axis=1)
    return na+nb-2*common
