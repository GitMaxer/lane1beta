"""I-20: explicit parameter-bank interventions, not a learning rule.
Only named tensors are transplanted. Caller owns full runtime rollback.
"""
import torch

def groups(core):
    m=core.moe_cortex; h=core.spiking_language_loop; out={}
    for name in ('ff','fb','rec'):
        out[name]=[(getattr(c,'w_'+name),k) for c in m.columns for k in ('w_slow','w_fast','mask')]
    out['dendrite']=[(c.dendrite,k) for c in m.columns for k in ('w_syn','alpha','w_apical_gate','w_branch_cascade')]
    out['inhibition']=[(c,k) for c in m.columns for k in ('w_pv','w_pv_in','w_sst_in','w_vip_in')]
    out['mesh']=[(m.synaptic_mesh,k) for k in ('zone_connection_weights','recurrent_connection_weights')]
    out['encoder']=[(h,k) for k in ('mesh_vector_encoder','temporal_encoder')]
    out['head']=[(h,'w_projector')]
    return out

def bank(core):
    return {n:tuple(getattr(o,k).detach().clone() for o,k in es) for n,es in groups(core).items()}

def transplant(core,source,names):
    live=groups(core); names=tuple(names); pending=[]
    if len(set(names))!=len(names) or any(n not in live or n not in source for n in names):raise ValueError('unknown/duplicate bank')
    for n in names:
        if len(live[n])!=len(source[n]):raise ValueError('bank length')
        for (o,k),x in zip(live[n],source[n]):
            v=getattr(o,k)
            if not isinstance(x,torch.Tensor) or x.shape!=v.shape or x.dtype!=v.dtype or not bool(torch.isfinite(x).all()):raise ValueError('incompatible bank tensor')
            pending.append((v,x))
    with torch.no_grad():
        for v,x in pending:v.copy_(x)

def change_report(initial,learned):
    if initial.keys()!=learned.keys():raise ValueError('bank mismatch')
    return {n:dict(cells=sum(a.numel() for a in xs),changed=sum(int((a!=b).sum()) for a,b in zip(xs,learned[n])),l1=sum(float((a.double()-b.double()).abs().sum()) for a,b in zip(xs,learned[n]))) for n,xs in initial.items()}
