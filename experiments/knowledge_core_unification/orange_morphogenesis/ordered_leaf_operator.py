"""M420: learn suffix edits from opaque ordered base-leaf source witnesses.
No target token id is used to execute a learned edit; unchanged prefix is
retained and native sparse bin binding operates on the predicted leaves.
This is observed BPE-role composition, not autonomous semantic acquisition.
"""
from dataclasses import dataclass
from collections import Counter,defaultdict
import numpy as np
import torch
from ziwago.core import harmonic_microzones as h
from .hmt_prefix_composer import generation

@dataclass(frozen=True,order=True)
class Rule:
    remove:tuple[int,...]
    append:tuple[int,...]
    context:tuple[int,...]
    length_kind:int # 0 wildcard; 1 single; 2 multi
    def apply(self,x):
        n=len(self.remove)
        if self.length_kind and (1 if len(x)==1 else 2)!=self.length_kind:return None
        if len(x)<=n or (n and x[-n:]!=self.remove):return None
        prefix=x[:-n]if n else x
        if self.context and (len(prefix)<len(self.context)or prefix[-len(self.context):]!=self.context):return None
        return prefix+self.append

def _seq(x):
    s=tuple(x)
    if not s or len(s)>512 or any(type(i)is not int or i<0 for i in s):raise ValueError('finite nonempty ordered leaf source')
    return s

def _observations(rows):
    rows=tuple((_seq(x),_seq(y))for x,y in rows)
    if len(set(x for x,y in rows))!=len(rows):raise ValueError('duplicate source leaf witness')
    return rows

def _candidate(x,y):
    i=0
    while i<min(len(x),len(y))and x[i]==y[i]:i+=1
    if i==0 or x==y or len(x)-i>3 or len(y)-i>3:return ()
    old=x[i:];new=y[i:];prefix=x[:i];typ=1 if len(x)==1 else 2
    return tuple(Rule(old,new,ctx,t) for ctx in ((),prefix[-1:],prefix[-2:])for t in (0,typ))

def _rank(rule,good):return (len(rule.remove)+len(rule.context),int(rule.length_kind!=0),good,rule)

@dataclass(frozen=True)
class RuleStatus:
    rule:Rule
    fit_yes:int
    fit_total:int
    cal_yes:int
    cal_total:int
    protected_yes:int
    protected_total:int
    status:str

class OrderedLeafOperator:
    def __init__(self,fit,cal,protected,*,min_support=3,fit_precision=.75,strict=True):
        f,c,p=map(_observations,(fit,cal,protected))
        if len({x for panel in (f,c,p)for x,y in panel})!=len(f)+len(c)+len(p):raise ValueError('source sets overlap')
        if min_support<2 or not .5<=fit_precision<=1:raise ValueError('invalid evidence policy')
        candidates=Counter(r for x,y in f for r in set(_candidate(x,y)))
        self._eligible={}
        for r,v in candidates.items():
            if v<min_support:continue
            applied=[(r.apply(x),y)for x,y in f if r.apply(x)is not None];n=len(applied);good=sum(z==y for z,y in applied)
            if good>=min_support and good/n>=fit_precision:self._eligible[r]=(good,n)
        def evidence(rows):
            yes=Counter();total=Counter()
            for x,y in rows:
                r=self.select(x)
                if r is not None:total[r]+=1;yes[r]+=r.apply(x)==y
            return yes,total
        cy,ct=evidence(c);py,pt=evidence(p);self.status={}
        for r,(good,n)in self._eligible.items():
            ok=ct[r]>=min_support and cy[r]==ct[r] if strict else ct[r]>=min_support and cy[r]/ct[r]>=fit_precision
            protect=pt[r]>=min_support and py[r]==pt[r] if strict else pt[r]>=min_support and py[r]/pt[r]>=fit_precision
            state='qualified'if ok and protect else ('cal_rejected'if not ok else 'protected_rejected')
            self.status[r]=RuleStatus(r,good,n,cy[r],ct[r],py[r],pt[r],state)
    def select(self,x):
        x=_seq(x);matches=[(r,v[0]) for r,v in self._eligible.items()if r.apply(x)is not None]
        return max(matches,key=lambda t:_rank(*t))[0]if matches else None
    def predict(self,x,*,audit_raw=False):
        x=_seq(x);r=self.select(x)
        if r is None or (not audit_raw and self.status[r].status!='qualified'):return None
        return r.apply(x)

def bind_predicted_leaves(encoder,sequences):
    """Existing native VSA binding on explicit predicted ordered leaves.
    No lookup of the target vocabulary ID, no state writes, exact witness.
    """
    before=generation(encoder);rng=torch.random.get_rng_state().clone();out=[]
    for x in sequences:
        x=_seq(x)
        if any(i>=encoder.n_base for i in x):raise ValueError('unresolved fallback leaf: refuse rather than invent a source token')
        raw=encoder._vsa_bind_bins([encoder.base_active_bins[i]for i in x]).detach().cpu().numpy()
        out.append(raw)
    if generation(encoder)!=before or not torch.equal(rng,torch.random.get_rng_state()):raise ValueError('native source changed')
    return h._canonical_bins(np.asarray(out,dtype=np.int64).reshape(-1,8,5))
