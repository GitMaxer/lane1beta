"""Incremental exact interval/L1 prefilter for Y387's original greedy policy."""
import numpy as np
from ..y385.budget import fence,Q
from ..y387.allocator import BASE,CAP,MAX_SWAPS,MAX_L1,optimize
class Bounds:
    def __init__(self,g,k,e,s):
        n=int(CAP*Q);mid=int(BASE*Q)
        on=(BASE+(1e-10-g)/k)*Q;off=(BASE+(-1e-10-g)/k)*Q
        if not np.isfinite(on).all() or not np.isfinite(off).all():raise ValueError('overflow')
        L=np.zeros((2,128),np.int64);H=np.full((2,128),n,np.int64);invalid=np.zeros((2,128),np.int64)
        L[1,e]=np.floor(np.clip(on[e],-1,n)).astype(np.int64)+1;H[0,e]=np.floor(np.clip(off[e],-1,n)).astype(np.int64)
        invalid[1]=(~e)|(on>=n);invalid[0]=e&(off<0)
        clip=np.minimum(np.maximum(mid,L),H)
        self.rows=np.stack((L,H,clip,abs(clip-mid),invalid),axis=-1);self.s=s.astype(int).copy();self.sums=self.rows[self.s,np.arange(128)].sum(axis=0);self.total=128*mid
    def changed(self,donor,receiver):
        return self.sums+self.rows[0,donor]-self.rows[1,donor]+self.rows[1,receiver]-self.rows[0,receiver]
    def allowed(self,t):
        lo,hi,clip,l1,invalid=map(int,t)
        return invalid==0 and lo<=self.total<=hi and l1+abs(clip-self.total)<=int(MAX_L1*Q)
    def accept(self,donor,receiver,t):
        self.s[donor]=0;self.s[receiver]=1;self.sums=t
def fast(gap,slope,eligible,spike,basal,*,priority_sham=False,zone=0):
    # Match the original validation; unusual numerical inputs fall back.
    g=np.asarray(gap,dtype=float);k=np.asarray(slope,dtype=float);e=np.asarray(eligible);s=np.asarray(spike);b=np.asarray(basal,dtype=float)
    if any(v.shape!=(128,) for v in (g,k,e,s,b)) or e.dtype!=bool or s.dtype!=bool or np.any(s&~e) or not np.isfinite(b).all() or np.any(b<0) or not np.array_equal(s,e&(g>0)) or type(priority_sham) is not bool or type(zone) is not int or zone not in (0,1) or not np.isfinite(g).all() or not np.isfinite(k).all() or np.any(k<=0):
        return optimize(gap,slope,eligible,spike,basal,priority_sham=priority_sham,zone=zone),0
    p=np.roll(b,47+14*zone) if priority_sham else b
    default=np.full(128,BASE,dtype='<f4');can_on=e&(g+k*(CAP-BASE)>1e-8);can_off=e&(g-k*BASE<-1e-8)
    donors=list(np.flatnonzero(s&can_off));receivers=list(np.flatnonzero(e&~s&can_on))
    donors.sort(key=lambda i:(p[i],i));receivers.sort(key=lambda i:(-p[i],i))
    desired=s.copy();out=default;swaps=[];checked=0;skips=0;bounds=Bounds(g,k,e,s)
    for receiver in receivers:
        if len(swaps)>=MAX_SWAPS or not donors:break
        for donor in donors:
            if p[receiver]<=p[donor]+1e-12:break
            checked+=1;t=bounds.changed(donor,receiver)
            if not bounds.allowed(t):skips+=1;continue
            candidate=desired.copy();candidate[donor]=False;candidate[receiver]=True
            q=fence(g,k,e,candidate,base=BASE,cap=CAP)
            if q is None:continue
            v,cert=q
            if float(np.abs(v-BASE).sum())>MAX_L1:continue
            margin=g+k*(v-BASE)
            if np.any(np.abs(margin[e])<2e-4):continue
            out=v.astype('<f4');desired=candidate;swaps.append((int(donor),int(receiver)));donors.remove(donor);bounds.accept(donor,receiver,t);break
    assert float(out.astype(float).sum())==192. and np.array_equal((g+k*(out-BASE)>0)&e,desired) and desired.sum()==s.sum()
    return (out,dict(swaps=swaps,checked=checked,base_count=int(s.sum()),predicted_count=int(desired.sum()),l1=float(np.abs(out.astype(float)-BASE).sum()),priority_gain=float(p[desired].sum()-p[s].sum()))),skips

def adaptive(gap,slope,eligible,spike,basal,*,priority_sham=False,zone=0):
    """Choose original narrow path when fewer than64 possible pairs."""
    g=np.asarray(gap,dtype=float);k=np.asarray(slope,dtype=float);e=np.asarray(eligible);s=np.asarray(spike)
    if g.shape!=k.shape or e.shape!=g.shape or s.shape!=g.shape or e.dtype!=bool or s.dtype!=bool:
        return (optimize(gap,slope,eligible,spike,basal,priority_sham=priority_sham,zone=zone),0)
    d=np.count_nonzero(s&e&(g-k*BASE<-1e-8));r=np.count_nonzero(e&~s&(g+k*(CAP-BASE)>1e-8))
    if d*r<64:return optimize(gap,slope,eligible,spike,basal,priority_sham=priority_sham,zone=zone),0
    return fast(gap,slope,eligible,spike,basal,priority_sham=priority_sham,zone=zone)
