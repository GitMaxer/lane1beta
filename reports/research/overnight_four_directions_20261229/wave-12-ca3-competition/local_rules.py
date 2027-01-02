"""Incremental local-field and event-balanced source memory candidates."""
import torch
from competition import bipolar,nodiag,Bank,retrieve
def storkey_step(w,xi):
    xi=xi.flatten()
    if w.shape!=(xi.numel(),xi.numel()) or not torch.isfinite(w).all() or not torch.isfinite(xi).all():
        raise ValueError('invalid pattern')
    if not torch.equal(w,w.T) and not torch.allclose(w,w.T,atol=1e-6,rtol=0.):
        raise ValueError('expected symmetric field')
    if not torch.all(w.diag()==0) or not torch.all((xi==1)|(xi==-1)):
        raise ValueError('expected bipolar zero-diagonal field')
    h=w@xi
    # h_i^(ij)=h_i-w_ij*x_j, with zero diagonal and symmetric w.
    dw=(torch.outer(xi,xi)-torch.outer(xi,h)-torch.outer(h,xi)+2*w)/xi.numel()
    return nodiag(w+dw)
def storkey(rows):
    x=bipolar(rows.flatten(1));w=torch.zeros((x.shape[1],x.shape[1]),dtype=x.dtype,device=x.device)
    for p in x:w=storkey_step(w,p)
    return w
def event_balanced(writes,labels,source_weight=None):
    """One unit of auto-memory increment per observed admitted event.
    Uses only actual writer samples; source/motor are physical phase tags.
    All source and motor trajectory samples remain in the trace.
    """
    n=len(writes[0]['cue']);w=torch.zeros(n,n)
    for i in labels:
        current=[v for v in writes if v['pair']==i]
        assert current
        if source_weight is None:
            rows=torch.tensor([v['code'] for v in current]);w+=rows.T@rows/(len(rows)*n)
        else:
            for name,weight in [('source',source_weight),('motor',1-source_weight)]:
                rows=torch.tensor([v['code'] for v in current if v['phase']==name])
                assert len(rows)>0
                w+=weight*(rows.T@rows/(len(rows)*n))
    return nodiag(w)
def variant(bank,w=None,seq=None):
    matrices=dict(bank.matrices)
    if w is not None:matrices['source_proj']=w
    return Bank(bank.w,bank.seq if seq is None else seq,bank.assoc,matrices,bank.mean,bank.anchors,bank.labels)
def policies(bank,writes,labels,source_rows):
    w=storkey(source_rows)
    return {
        'source_storkey':(variant(bank,w=w),'source_proj'),
        'event_balanced_all':(variant(bank,w=event_balanced(writes,labels)),'source_proj'),
        'event_balanced_halfsource':(variant(bank,w=event_balanced(writes,labels,.5)),'source_proj'),
        'source_proj_direction_only':(variant(bank,seq=(bank.seq-bank.seq.T)/2.),'source_proj_seq'),
        'source_storkey_direction_only':(variant(bank,w=w,seq=(bank.seq-bank.seq.T)/2.),'source_proj_seq')
    }
