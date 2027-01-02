"""GEO13 chart constructed from exact source before a declared noisy transport.

No remapping of noisy native C. The precision parameter is source chart build
context, not HKB authority or a learned entity identity.
"""
from dataclasses import dataclass
import hashlib,math
import numpy as np
from .taxonomy_lineage_geometry import LineageGeometry,META_WIDTH,_slots,_positive_ridge,_positive_scale
from .taxonomy_prefix_batch import encode_prefix_batch

WIDTH=64
BUDGETS=(.001,.01,.05)
RADIAL=(.2,.35,.5,.75,1.,1.3)
GRIDS={'hyperbolic_nested_rotor':RADIAL,'euclidean_nested_rotor':RADIAL,'euclidean_prefix_sum':(.7,.85,1.,1.15,1.3,1.5),'euclidean_rank_slots':(0.,.01,.1,.3,1.,3.)}
CONTROL_MODES=('euclidean_nested_rotor','euclidean_prefix_sum','euclidean_rank_slots')


def radial_cap(sigma):
    if sigma not in BUDGETS:raise ValueError('unsupported explicit precision budget')
    # Heuristic local angular resolution, not pair-separation certificate.
    alpha=math.asin(sigma/(1-sigma));return math.log(math.sqrt(2)/(4*alpha))/6


@dataclass(frozen=True,eq=False)
class PrecisionConditionedChart(LineageGeometry):
    declared_sigma:float

    def __post_init__(self):
        if self.mode not in GRIDS or self.variant not in GRIDS[self.mode] or self.width!=WIDTH or self.declared_sigma not in BUDGETS or not isinstance(self.seed,int):raise ValueError('unsupported source chart build')
        a=np.asarray(self.metadata,dtype=np.float64)
        if a.shape!=(META_WIDTH,) or not np.isfinite(a).all() or np.any(a<0) or np.any(a[:9]>100) or a[10]!=self.declared_sigma or a[11]!=radial_cap(self.declared_sigma):raise ValueError('invalid precision metadata')
        if not isinstance(self.fit_digest,str) or len(self.fit_digest)!=64 or any(c not in '0123456789abcdef' for c in self.fit_digest):raise ValueError('invalid training inventory digest')
        object.__setattr__(self,'metadata',np.frombuffer(a.tobytes(),dtype=np.float64))

    @property
    def state_digest(self):
        h=hashlib.sha256(b'GEO13:precision-conditioned:v1\0'+f'{self.mode}:{self.variant}:{self.width}:{self.seed}:{self.declared_sigma}:{self.fit_digest}'.encode());h.update(np.asarray(self.metadata,dtype='<f8').tobytes());return h.hexdigest()

    def validate_declared_budget(self,sigma):
        if not np.isfinite(sigma) or sigma<0 or sigma>self.declared_sigma:raise ValueError('source chart not qualified for declared transport budget')


def direction_bank(prefixes,seed,salt):
    out=[]
    for p in prefixes:
        h=hashlib.sha256(b'GEO13:transport-noise:v1\0'+str(seed).encode()+b'\0'+salt.encode()+b'\0'+';'.join(p).encode()).digest();r=np.random.default_rng(int.from_bytes(h[:8],'little'));v=r.normal(size=WIDTH);v/=np.linalg.norm(v);out.append(v)
    return np.stack(out)


def perturb(codes,unit_noise,sigma):
    a=np.asarray(codes,dtype=np.float64);u=np.asarray(unit_noise,dtype=np.float64)
    if a.ndim!=2 or a.shape!=u.shape or a.shape[1]!=WIDTH or sigma not in BUDGETS or not np.isfinite(a).all() or not np.isfinite(u).all() or not np.allclose(np.linalg.norm(u,axis=1),1.,atol=2e-14,rtol=0):raise ValueError('invalid bounded transport scenario')
    return a+sigma*np.linalg.norm(a,axis=1,keepdims=True)*u


@dataclass(frozen=True)
class PairBank:
    prefixes:tuple
    left:np.ndarray
    right:np.ndarray
    target:np.ndarray
    source_digest:str


def pair_inventory(inv):
    unique=tuple(sorted({p for a,b in inv.pairs for p in (a,b)}));ix={p:i for i,p in enumerate(unique)};return PairBank(unique,np.array([ix[a] for a,b in inv.pairs]),np.array([ix[b] for a,b in inv.pairs]),inv.target,inv.sha)


def _fit_digest(bank,directions,sigma,seed):
    h=hashlib.sha256(b'GEO13:FIT:v1\0'+bank.source_digest.encode()+f'{sigma}:{seed}'.encode())
    for v in directions:h.update(np.asarray(v,dtype='<f8').tobytes())
    return h.hexdigest()


def fit_precision_chart(bank,directions,mode,variant,seed,sigma):
    if len(directions)!=2:raise ValueError('two independent FIT transport draws required')
    meta=np.zeros(META_WIDTH);meta[:9]=1.;meta[10]=sigma;meta[11]=radial_cap(sigma);digest=_fit_digest(bank,directions,sigma,seed)
    def make():return PrecisionConditionedChart(mode,variant,WIDTH,seed,meta,digest,sigma)
    model=make();codes=encode_prefix_batch(model,bank.prefixes).codes
    if mode=='euclidean_rank_slots' and variant>0:
        slots=_slots(WIDTH);features=[]
        for u in directions:
            x=perturb(codes,u,sigma);diff=x[bank.left]-x[bank.right];features.append(np.stack([np.sum(diff[:,i:j]**2,axis=1) for i,j in zip(slots[:-1],slots[1:])],axis=1))
        meta[2:9]=_positive_ridge(np.concatenate(features),np.tile(bank.target,len(directions)),variant);model=make();codes=encode_prefix_batch(model,bank.prefixes).codes
    measures=[]
    for u in directions:
        q=perturb(codes,u,sigma);measures.append(model.raw_factors(q[bank.left],q[bank.right])[:,0])
    meta[0]=_positive_scale(np.concatenate(measures),np.tile(bank.target,len(directions)));return make()


def score_pair_draws(model,bank,directions):
    if len(directions)!=2:raise ValueError('two independent evaluation transport draws required')
    x=encode_prefix_batch(model,bank.prefixes).codes;out=[]
    for u in directions:
        q=perturb(x,u,model.declared_sigma);d=model.score_distance(q[bank.left],q[bank.right]);out.append(float(np.sqrt(np.mean((d-bank.target)**2))))
    exact=model.score_distance(x[bank.left],x[bank.right]);return dict(mean_noisy_rmse=float(np.mean(out)),draw_rmse=out,exact_rmse=float(np.sqrt(np.mean((exact-bank.target)**2))),count=len(bank.target))
