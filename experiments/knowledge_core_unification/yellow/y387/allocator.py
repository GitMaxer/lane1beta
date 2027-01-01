"""Experimental local same-state comparator count constraint; no native imports."""
import numpy as np
from ..y385.budget import fence,possible
BASE=1.5;CAP=6.;MAX_SWAPS=8;MAX_L1=24.
def optimize(gap,slope,eligible,spike,basal,*,priority_sham=False,zone=0):
    g=np.asarray(gap,dtype=float);k=np.asarray(slope,dtype=float);e=np.asarray(eligible);s=np.asarray(spike);b=np.asarray(basal,dtype=float)
    if any(v.shape!=(128,) for v in (g,k,e,s,b)) or e.dtype!=bool or s.dtype!=bool or np.any(s&~e) or not np.isfinite(b).all() or np.any(b<0) or not np.array_equal(s,e&(g>0)):raise ValueError('exact local comparator receipt')
    if type(priority_sham) is not bool or type(zone) is not int or zone not in (0,1):raise ValueError('priority')
    if not np.isfinite(g).all() or not np.isfinite(k).all() or np.any(k<=0):raise ValueError('finite slope')
    p=np.roll(b,47+14*zone) if priority_sham else b
    default=np.full(128,BASE,dtype='<f4');can_on=e&(g+k*(CAP-BASE)>1e-8);can_off=e&(g-k*BASE<-1e-8)
    donors=list(np.flatnonzero(s&can_off));receivers=list(np.flatnonzero(e&~s&can_on))
    donors.sort(key=lambda i:(p[i],i));receivers.sort(key=lambda i:(-p[i],i))
    desired=s.copy();out=default;swaps=[];checked=0
    # Greedy fit-only measured local priority; a feasibility certificate
    # prevents any accepted swap that would increase local spike count.
    for receiver in receivers:
        if len(swaps)>=MAX_SWAPS or not donors:break
        for donor in donors:
            if p[receiver]<=p[donor]+1e-12:break
            candidate=desired.copy();candidate[donor]=False;candidate[receiver]=True;checked+=1
            q=fence(g,k,e,candidate,base=BASE,cap=CAP)
            if q is None:continue
            v,cert=q
            if float(np.abs(v-BASE).sum())>MAX_L1:continue
            # Native FP32 voltage calculation is only predicted to finite
            # tolerance; avoid certifying close comparator boundaries.
            margin=g+k*(v-BASE)
            if np.any(np.abs(margin[e])<2e-4):continue
            out=v.astype('<f4');desired=candidate;swaps.append((int(donor),int(receiver)));donors.remove(donor);break
    assert float(out.astype(float).sum())==192. and np.array_equal((g+k*(out-BASE)>0)&e,desired) and desired.sum()==s.sum()
    return out,dict(swaps=swaps,checked=checked,base_count=int(s.sum()),predicted_count=int(desired.sum()),l1=float(np.abs(out.astype(float)-BASE).sum()),priority_gain=float(p[desired].sum()-p[s].sum()))
