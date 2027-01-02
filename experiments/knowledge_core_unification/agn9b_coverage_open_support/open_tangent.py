"""Receptor residual confined to current pre-event open cells.
Projection onto intersection of support and existing sum/role/context
orthogonality; no future innovation or changes to threshold, gate or W.
The base dual tangent and physical angle remain unchanged.
"""
from contextlib import contextmanager
import numpy as np
from receptor import role_feature,orthogonal_chart,normal_residual,MAX_RESIDUAL
from geometry import unit,ANGLE_LADDER
from state_conditioned_receptor import conditioned_residual

def supported_residual(raw,Q,weights,opened,policy='open',seed=0):
    r=normal_residual(raw,Q);nr=float(np.linalg.norm(r));r*=min(1.,MAX_RESIDUAL/max(nr,1e-30));nr=float(np.linalg.norm(r))
    w=np.asarray(weights,float);o=np.asarray(opened,bool)
    if w.shape!=r.shape or o.shape!=r.shape or not np.isfinite(w).all():raise ValueError('state ABI')
    if nr<1e-12:return r,False
    if policy=='shuffled_open':
        p=np.random.default_rng(seed).permutation(len(r));w=w[p];o=o[p]
    elif policy!='open':raise ValueError('policy')
    if not np.any(o):return r,False
    # The supported vector is orthogonal to all full-space constraints if
    # its restriction is orthogonal to their restriction. Include ones
    # explicitly; projecting globally after masking would leak to closed cells.
    X=np.column_stack([np.ones(len(r))/np.sqrt(len(r)),Q])[o]
    u,s,_=np.linalg.svd(X,full_matrices=False);rank=int((s>1e-10*max(1.,float(s[0]))).sum());U=u[:,:rank]
    v=r[o]*w[o];v-=U@(U.T@v);nv=float(np.linalg.norm(v))
    if nv<max(1e-12,.10*nr):return r,False
    y=np.zeros_like(r);y[o]=v*(nr/nv)
    if abs(y.sum())>1e-9 or np.linalg.norm(Q.T@y)>1e-9 or np.any(y[~o]!=0):raise RuntimeError('support certificate')
    return y,True

def open_pack(g,alpha,branch,ff,contacts,weights,maps,opened):
    g=np.asarray(g,float);n=len(g);alpha=np.asarray(alpha,float);branch=np.asarray(branch,float);ff=np.asarray(ff,float);contacts=np.asarray(contacts,float);weights=np.asarray(weights,float);opened=np.asarray(opened,bool)
    if g.shape!=(n,) or alpha.shape!=(n,7) or branch.shape!=(7,) or ff.shape!=(n,64) or contacts.shape!=(7,64) or weights.shape!=(n,) or opened.shape!=(n,) or np.any((g<0)|(g>8)) or np.any((weights<0)|(weights>1)) or not all(np.isfinite(v).all() for v in (g,alpha,branch,ff,contacts,weights)):raise ValueError('native ABI')
    f=role_feature(branch,contacts);u,rho,d,Q=orthogonal_chart(g,alpha,branch,ff,contacts,weights);base={k:g.astype(np.float32) for k in maps};diag=dict(feature=f,basis=Q,base_direction=d,radius=float(rho),angle=0.)
    if rho<1e-10 or np.linalg.norm(d)<1e-10:return base,0.,{},diag
    ds={};rn={};used={};leak={}
    for k,m in maps.items():
        if m.n!=n:raise ValueError('receiver size')
        p=getattr(m,'policy','static');seed=getattr(m,'seed',0);raw=m.respond(f)
        if p in ('open','shuffled_open'):r,ok=supported_residual(raw,Q,weights,opened,p,seed)
        else:r,ok=conditioned_residual(raw,Q,weights,p,seed)
        ds[k]=unit(d+r);rn[k]=float(np.linalg.norm(r));used[k]=ok;leak[k]=float(np.linalg.norm(r[~opened]))
    for angle in ANGLE_LADDER:
        ys={k:g.mean()+rho*(np.cos(angle)*u+np.sin(angle)*v) for k,v in ds.items()}
        if any(np.any((v<0)|(v>8)) for v in ys.values()):continue
        ys={k:v.astype(np.float32) for k,v in ys.items()}
        for v in ys.values():
            if not np.isclose(v.astype(float).sum(),g.sum(),rtol=2e-7,atol=2e-6) or not np.isclose(np.sum(v.astype(float)**2),np.sum(g**2),rtol=2e-7,atol=2e-6):raise RuntimeError('native conservation')
        diag.update(angle=angle,residual_norm=rn,directions=ds,supported=used,closed_norm=leak,opened=int(opened.sum()));return ys,angle,{k:float(np.linalg.norm(v.astype(float)-g)) for k,v in ys.items()},diag
    return base,0.,{},diag

@contextmanager
def scoped_open():
    import receiver_adapter
    od=receiver_adapter.distribution;op=receiver_adapter.receiver_pack;pending=[];stats={}
    def distribution(pre,g):
        if pending:raise RuntimeError('stale mask')
        pending.append(pre.base.open_mask.detach().cpu().numpy().reshape(-1).copy());return od(pre,g)
    def pack(g,alpha,branch,ff,contacts,weights,maps):
        if len(pending)!=1:raise RuntimeError('missing current pre mask')
        y,a,d,r=open_pack(g,alpha,branch,ff,contacts,weights,maps,pending.pop())
        for k,ok in r.get('supported',{}).items():
            s=stats.setdefault(k,dict(pack_slots=0,used=0,closed_norm_sum=0.,closed_norm_max=0.));s['pack_slots']+=1;s['used']+=int(ok);s['closed_norm_sum']+=r['closed_norm'][k];s['closed_norm_max']=max(s['closed_norm_max'],r['closed_norm'][k])
        return y,a,d,r
    receiver_adapter.distribution=distribution;receiver_adapter.receiver_pack=pack
    try:yield stats
    finally:
        receiver_adapter.distribution=od;receiver_adapter.receiver_pack=op
