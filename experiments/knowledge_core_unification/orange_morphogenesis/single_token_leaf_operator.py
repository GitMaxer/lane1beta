"""M426: qualify a learned edit *within its explicit executable domain*.
Single-token task only: predictions which re-collapse to zero/multiple
native BPE tokens are refusals, not incorrect single-token assertions. The
restriction is identical in FIT, CAL, protected and held inference and is
not chosen from correctness. No fallback to a different rule after refusal.
For multi-piece tasks use a separate operator, not this selection gate.
"""
from collections import Counter
from dataclasses import dataclass
from .ordered_leaf_operator import _candidate,_observations,_seq,_rank
from .opaque_byte_codec import ByteCodec

@dataclass(frozen=True)
class DomainRuleEvidence:
    fit_good:int
    fit_valid:int
    fit_refused:int
    cal_good:int
    cal_valid:int
    cal_refused:int
    protected_good:int
    protected_valid:int
    protected_refused:int
    status:str

class SingleTokenLeafOperator:
    def __init__(self,codec,fit,cal,protected,*,min_support=3,fit_precision=.75):
        if type(codec)is not ByteCodec or min_support<2 or not .5<=fit_precision<=1:raise ValueError('explicit codec and bounded support policy')
        self.codec=codec;f,c,p=map(_observations,(fit,cal,protected))
        if len({x for panel in (f,c,p)for x,y in panel})!=len(f)+len(c)+len(p):raise ValueError('source sets overlap')
        if any(len(codec.collapse(y))!=1 for panel in (f,c,p)for x,y in panel):raise ValueError('single-token task evidence required')
        cand=Counter(r for x,y in f for r in set(_candidate(x,y)));self.eligible={}
        cache={}
        def single(z):
            if z not in cache:cache[z]=len(codec.collapse(z))==1
            return cache[z]
        for r,v in cand.items():
            if v<min_support:continue
            applied=[(r.apply(x),y)for x,y in f if r.apply(x)is not None];valid=[(z,y)for z,y in applied if single(z)];good=sum(z==y for z,y in valid)
            if good>=min_support and good/len(valid)>=fit_precision:self.eligible[r]=(good,len(valid),len(applied)-len(valid))
        def evidence(rows):
            yes,total,refused=Counter(),Counter(),Counter()
            for x,y in rows:
                r=self.select(x)
                if r is None:continue
                z=r.apply(x)
                if not single(z):refused[r]+=1;continue
                total[r]+=1;yes[r]+=z==y
            return yes,total,refused
        cy,ct,cr=evidence(c);py,pt,pr=evidence(p);self.status={}
        for r,(good,n,refused)in self.eligible.items():
            ok=ct[r]>=min_support and cy[r]==ct[r];protect=pt[r]>=min_support and py[r]==pt[r];status='qualified'if ok and protect else ('cal_rejected'if not ok else 'protected_rejected')
            self.status[r]=DomainRuleEvidence(good,n,refused,cy[r],ct[r],cr[r],py[r],pt[r],pr[r],status)
    def select(self,x):
        x=_seq(x);matches=[(r,v[0])for r,v in self.eligible.items()if r.apply(x)is not None];return max(matches,key=lambda t:_rank(*t))[0]if matches else None
    def predict(self,x,*,audit_raw=False):
        x=_seq(x);r=self.select(x)
        if r is None or(not audit_raw and self.status[r].status!='qualified'):return None
        z=r.apply(x);return z if len(self.codec.collapse(z))==1 else None
