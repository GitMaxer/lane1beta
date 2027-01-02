"""Experimental fixed-width 67D receptor feature chart.
Stock normalizes role scalars and role contacts separately, removing their
relative magnitude. A FIT-only scale retains measured amplitude ratio
without changing source geometry, native weights, or the 64D interface.
"""
from dataclasses import dataclass
from contextlib import contextmanager
import numpy as np
from receptor import normal_residual,orthogonal_chart,MAX_RESIDUAL
from geometry import ROLE,unit,ANGLE_LADDER

def raw_feature(branch,contacts):
    b=np.asarray(branch,float);c=np.asarray(contacts,float)
    if b.shape!=(7,) or c.shape!=(7,64) or not np.isfinite(np.r_[b,c.ravel()]).all():raise ValueError('feature ABI')
    return np.concatenate([b[list(ROLE)],c[list(ROLE)].sum(0)])

def feature(raw,mode='stock',scale=(1.,1.)):
    x=np.asarray(raw,float)
    if x.shape!=(67,) or not np.isfinite(x).all():raise ValueError('raw local feature')
    b,c=x[:3],x[3:]
    if mode=='stock':return np.concatenate([unit(b),unit(c)])/np.sqrt(2.)
    s=np.asarray(scale,float)
    if s.shape!=(2,) or np.any(s<=0) or not np.isfinite(s).all():raise ValueError('amplitude scaler')
    if mode=='joint':return unit(np.r_[b/s[0],c/s[1]])
    if mode=='ratio_sham':
        # Same possible amplitude ratios, swap association of the two typed
        # components; no reversal of role/contact coordinates.
        nb,nc=np.linalg.norm(b)/s[0],np.linalg.norm(c)/s[1]
        return unit(np.r_[unit(b)*nc,unit(c)*nb])
    raise ValueError('chart mode')

def fit_scale(pairs,z):
    x=[np.asarray(r['raw_feature']) for p in pairs for r in p['zones'].get(z,())]
    if not x:return (1.,1.)
    b=np.linalg.norm(np.stack(x)[:,:3],axis=1);c=np.linalg.norm(np.stack(x)[:,3:],axis=1)
    return tuple(max(1e-12,float(np.sqrt(np.mean(v*v)))) for v in (b,c))

def adapt_pairs(pairs,scales,mode):
    return [dict(p,zones={z:tuple(dict(r,feature=feature(r['raw_feature'],mode,scales[z])) for r in e) for z,e in p['zones'].items()}) for p in pairs]

@dataclass(frozen=True)
class ChartMap:
    map:object
    mode:str='stock'
    scale:tuple=(1.,1.)
    @property
    def n(self):return self.map.n
    @property
    def rank(self):return self.map.rank
    def respond(self,f):return self.map.respond(f)

def amplitude_pack(g,alpha,branch,ff,contacts,weights,maps):
    g=np.asarray(g,float);n=len(g);alpha=np.asarray(alpha,float);branch=np.asarray(branch,float);ff=np.asarray(ff,float);contacts=np.asarray(contacts,float);weights=np.asarray(weights,float)
    if g.shape!=(n,) or alpha.shape!=(n,7) or branch.shape!=(7,) or ff.shape!=(n,64) or contacts.shape!=(7,64) or weights.shape!=(n,) or np.any((g<0)|(g>8)) or np.any((weights<0)|(weights>1)) or not all(np.isfinite(v).all() for v in (g,alpha,branch,ff,contacts,weights)):raise ValueError('native ABI')
    raw=raw_feature(branch,contacts);u,rho,d,Q=orthogonal_chart(g,alpha,branch,ff,contacts,weights);base={k:g.astype(np.float32) for k in maps};diag=dict(feature=feature(raw),basis=Q,base_direction=d,radius=float(rho),angle=0.)
    if rho<1e-10 or np.linalg.norm(d)<1e-10:return base,0.,{},diag
    ds={};rn={}
    for k,m in maps.items():
        if m.n!=n:raise ValueError('receiver size')
        f=feature(raw,getattr(m,'mode','stock'),getattr(m,'scale',(1.,1.)));r=normal_residual(m.respond(f),Q);nr=np.linalg.norm(r);r*=min(1.,MAX_RESIDUAL/max(nr,1e-30));ds[k]=unit(d+r);rn[k]=float(np.linalg.norm(r))
    for angle in ANGLE_LADDER:
        ys={k:g.mean()+rho*(np.cos(angle)*u+np.sin(angle)*v) for k,v in ds.items()}
        if any(np.any((v<0)|(v>8)) for v in ys.values()):continue
        ys={k:v.astype(np.float32) for k,v in ys.items()}
        for v in ys.values():
            if not np.isclose(v.astype(float).sum(),g.sum(),rtol=2e-7,atol=2e-6) or not np.isclose(np.sum(v.astype(float)**2),np.sum(g**2),rtol=2e-7,atol=2e-6):raise RuntimeError('native conservation')
        diag.update(angle=angle,residual_norm=rn,directions=ds);return ys,angle,{k:float(np.linalg.norm(v.astype(float)-g)) for k,v in ys.items()},diag
    return base,0.,{},diag

@contextmanager
def scoped_amplitude():
    import native_acquisition,receiver_adapter
    from receiver_adapter import ReceiverAdapter
    class RawReceiver(ReceiverAdapter):
        def events(self,row,diag):
            r=super().events(row,diag)
            for b in row['branches']:
                z=b['zone'];br=np.asarray(b['presented_raw_projection'],float)-np.asarray(b['base_raw_projection'],float)
                r[z]['raw_feature']=raw_feature(br,np.asarray(b['delivered'],float))
            return r
    old=native_acquisition.ReceiverAdapter;pack=receiver_adapter.receiver_pack
    native_acquisition.ReceiverAdapter=RawReceiver;receiver_adapter.receiver_pack=amplitude_pack
    try:yield
    finally:native_acquisition.ReceiverAdapter=old;receiver_adapter.receiver_pack=pack
