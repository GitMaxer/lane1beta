"""Experimental state-conditioned local receptor, equal angular dose.
Only pre-event expected receptivity weights can guide learned residual
orientation. No access to future stochastic innovations or target tokens.
"""
from dataclasses import dataclass
from contextlib import contextmanager
import numpy as np
from receptor import role_feature,orthogonal_chart,normal_residual,MAX_RESIDUAL
from geometry import unit,ANGLE_LADDER

@dataclass(frozen=True)
class PolicyMap:
    map:object
    policy:str='static'
    seed:int=0
    @property
    def n(self):return self.map.n
    @property
    def rank(self):return self.map.rank
    def respond(self,f):return self.map.respond(f)

def conditioned_residual(raw,Q,weights,policy,seed=0):
    r=normal_residual(raw,Q);nr=np.linalg.norm(r);r*=min(1.,MAX_RESIDUAL/max(nr,1e-30));nr=np.linalg.norm(r)
    if policy=='static' or nr<1e-12:return r,False
    w=np.asarray(weights,float)
    if w.shape!=r.shape or not np.isfinite(w).all() or np.any((w<0)|(w>1)):raise ValueError('receptivity ABI')
    if policy=='shuffled':w=w[np.random.default_rng(seed).permutation(len(w))]
    elif policy!='conditioned':raise ValueError('policy')
    v=normal_residual(r*w,Q);nv=np.linalg.norm(v)
    # Abstain when expected gate cannot support this learned direction;
    # compare pure orientation only at exactly matched residual norm.
    if nv<max(1e-12,.10*nr):return r,False
    return v*(nr/nv),True

def state_pack(g,alpha,branch,ff,contacts,weights,maps):
    g=np.asarray(g,float);n=len(g);alpha=np.asarray(alpha,float);branch=np.asarray(branch,float);ff=np.asarray(ff,float);contacts=np.asarray(contacts,float);weights=np.asarray(weights,float)
    if g.shape!=(n,) or alpha.shape!=(n,7) or branch.shape!=(7,) or ff.shape!=(n,64) or contacts.shape!=(7,64) or weights.shape!=(n,) or np.any((g<0)|(g>8)) or np.any((weights<0)|(weights>1)) or not all(np.isfinite(v).all() for v in (g,alpha,branch,ff,contacts,weights)):raise ValueError('native receptive ABI')
    f=role_feature(branch,contacts);u,rho,d,Q=orthogonal_chart(g,alpha,branch,ff,contacts,weights);base={k:g.astype(np.float32) for k in maps};diag=dict(feature=f,basis=Q,base_direction=d,radius=float(rho),angle=0.)
    if rho<1e-10 or np.linalg.norm(d)<1e-10:return base,0.,{},diag
    dirs={};residual_norm={};conditioned={}
    for k,m in maps.items():
        if m.n!=n:raise ValueError('receiver zone shape')
        r,used=conditioned_residual(m.respond(f),Q,weights,getattr(m,'policy','static'),getattr(m,'seed',0));dirs[k]=unit(d+r);residual_norm[k]=float(np.linalg.norm(r));conditioned[k]=used
    for angle in ANGLE_LADDER:
        ys={k:g.mean()+rho*(np.cos(angle)*u+np.sin(angle)*v) for k,v in dirs.items()}
        if any(np.any((v<0)|(v>8)) for v in ys.values()):continue
        ys={k:v.astype(np.float32) for k,v in ys.items()}
        for v in ys.values():
            if not np.isclose(v.astype(float).sum(),g.sum(),rtol=2e-7,atol=2e-6) or not np.isclose(np.sum(v.astype(float)**2),np.sum(g**2),rtol=2e-7,atol=2e-6):raise RuntimeError('native conductor conservation')
        diag.update(angle=angle,residual_norm=residual_norm,directions=dirs,conditioned=conditioned)
        return ys,angle,{k:float(np.linalg.norm(v.astype(float)-g)) for k,v in ys.items()},diag
    return base,0.,{},diag

@contextmanager
def scoped_state_readout():
    import receiver_adapter
    old=receiver_adapter.receiver_pack
    receiver_adapter.receiver_pack=state_pack
    try:yield
    finally:receiver_adapter.receiver_pack=old
