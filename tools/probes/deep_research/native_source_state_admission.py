"""Research V657: admit a physical-state transition by paired source margins.

Frozen linear-score constraints certify one feature table only. For a real
new owner, independently recapture the same source input/teacher positions.
The predeclared gate retains all previously positive CONTENT and STOP rows
through the transition, without routing answers, using heldout labels, or
requiring preservation of a previously wrong margin. A continuous frozen
margin floor is reported as a stricter diagnostic, not silently relaxed.
"""
from __future__ import annotations
import torch

def eventful_keys(receipts):
    out=[]
    for r in receipts:
        for p in r["positions"]:
            if p["eventful"]:
                out.append((r["key"],int(p["position"]),int(p["target"])))
    if len(set(out))!=len(out):raise ValueError("duplicate actual source event key")
    return tuple(out)

@torch.no_grad()
def full_source_gaps(W,X,y,eos):
    if (W.ndim!=2 or X.ndim!=2 or X.shape[1]!=W.shape[0] or y.shape!=(len(X),) or y.dtype!=torch.long or
        type(eos) is not int or not 0<=eos<W.shape[1] or bool(((y<0)|(y>=W.shape[1])).any()) or not bool(torch.isfinite(X).all())):
        raise ValueError("invalid physical source score geometry")
    x=X.to(device=W.device,dtype=torch.float64);y=y.to(W.device)
    s=torch.cat([x@W[:,i:i+2048].double() for i in range(0,W.shape[1],2048)],dim=1)
    if not bool(torch.isfinite(s).all()):raise ValueError("nonfinite physical source scores")
    idx=torch.arange(len(x),device=W.device);target=s[idx,y];others=s.clone()
    others[idx,y]=-torch.inf;others[:,eos]=-torch.inf
    content=target-others.max(dim=1).values
    role=torch.where(y!=eos,target-s[:,eos],content)
    return torch.where(y!=eos,content,torch.zeros_like(content)).cpu(),role.cpu()

def source_state_admission(pre_keys,pre_content,pre_role,post_keys,post_content,post_role,*,eos_token,margin=.1,tolerance=2e-6):
    if not 0<margin<=1 or not 0<tolerance<=2e-6 or type(eos_token) is not int:raise ValueError("invalid source admission policy")
    def inventory(keys,c,r):
        if len(set(keys))!=len(keys) or c.shape!=(len(keys),) or r.shape!=c.shape or not bool(torch.isfinite(c).all()&torch.isfinite(r).all()):
            raise ValueError("unqualified source margin inventory")
        return {k:(float(a),float(b)) for k,a,b in zip(keys,c,r,strict=True)}
    a=inventory(pre_keys,pre_content,pre_role);b=inventory(post_keys,post_content,post_role)
    rows=[];protected=lost=0;worst_c=worst_r=0.
    for k,(c,r) in a.items():
        stop=k[2]==eos_token
        qualified=r>0 and (stop or c>0)
        protected+=qualified
        if k not in b:
            lost+=qualified
            rows.append(dict(key=k,protected=qualified,post_eventful=False,pre_content=c,pre_role=r,retained=False))
            continue
        cc,rr=b[k]
        retained=rr>0 and (stop or cc>0)
        lost+=qualified and not retained
        worst_c=max(worst_c,max(0.,min(c,margin)-cc) if not stop else 0.)
        worst_r=max(worst_r,max(0.,min(r,margin)-rr))
        rows.append(dict(key=k,protected=qualified,post_eventful=True,pre_content=c,pre_role=r,post_content=cc,post_role=rr,retained=retained))
    return dict(admitted=bool(protected>0 and lost==0),policy="preserve_all_previously_positive_paired_source_positions",
                pre_eventful=len(a),post_eventful=len(b),protected=protected,lost=lost,
                missing_pre_rows=sum(k not in b for k in a),new_post_rows=sum(k not in a for k in b),
                continuous_floor_content_shortfall=worst_c,continuous_floor_role_shortfall=worst_r,
                continuous_floor_pass=bool(set(a)<=set(b) and max(worst_c,worst_r)<=tolerance),
                rows=rows)
