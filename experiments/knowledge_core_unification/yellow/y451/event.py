"""Real current spike AND same-column Mesh winner opportunity plan.
No implied opportunity from an analog branch call or previous state.
"""
import numpy as np
from experiments.knowledge_core_unification.yellow.y437.audit import unpack

def opportunities(frames,k=7):
    out=np.zeros((len(frames),2,k),bool)
    for i,f in enumerate(frames):
        sp=unpack(f['spikes']);src=unpack(f['source']);assert sp.shape==(2,1,128)
        for z in range(2):
            if z in f['active'] and (sp[z]>0).any() and (src==z).any():out[i,z,:]=True
    return out

def branch_increment(tree,rows):
    """Infer raw projected increment from actual branch prior/post and stock afferent.
    Caller must independently admit current event on that exact tick.
    """
    before=unpack(rows['prior_v'])[0].astype(float);after=unpack(rows['branch_v'])[0].astype(float);base=unpack(rows['raw_input'])[0].astype(float)
    dt=float(rows['dt']);lam=-np.expm1(-dt/10.)
    n=(after-(1-lam)*before+70*lam)/(60*lam)
    if not np.isfinite(n).all() or np.max(np.ptp(n,axis=0))>1e-4:raise ValueError('native branch assumption')
    n=n.mean(0)
    if tree.enable_deep_7level and tree.k>=5:
        c=tree.w_branch_cascade.detach().cpu().double().numpy();t=np.linalg.solve(c,n)
        if np.max(abs(t))>=.999:raise ValueError('saturated cascade')
        n=np.arctanh(t)
    w=tree.w_syn.detach().cpu().double().numpy();m=tree.mask.detach().cpu().numpy()
    return n-(w*(np.arange(tree.k)[:,None]==m))@base

def recover(mapping,trees,rows,frames,scale,*,require_events):
    op=opportunities(frames,trees[0].k);v=np.zeros((2,128),float);seen=np.zeros_like(v,dtype=bool);qualified=0;slots=0
    for z,assignments in enumerate(mapping.assignments):
        cache={}
        for p,t,b in assignments:
            slots+=1;admitted=bool(op[t,z,b]);qualified+=int(admitted)
            if require_events and not admitted:continue
            if t not in cache:cache[t]=branch_increment(trees[z],rows[z][t])
            v[z,p]=cache[t][b]/scale;seen[z,p]=True
    return v,seen,qualified,slots
