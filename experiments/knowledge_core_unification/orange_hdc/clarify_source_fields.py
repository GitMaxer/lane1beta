"""Exact bounded field-partition question planner, no fact answer or authority."""
from functools import lru_cache
import math
from native_flat_scope import require
def canonical(slots):
    require(type(slots)in(tuple,list)and len(slots)<=32 and all(type(s)is tuple and 1<=len(s)<=8 and all(type(a)is str and 0<len(a)<=256 for a in s)for s in slots),'bounded exact typed candidate slots')
    out=tuple(sorted(set(slots)));require(not out or all(len(s)==len(out[0])for s in out),'same typed field geometry');return out
def parts(slots,field):
    d={}
    for s in slots:d.setdefault(s[field],[]).append(s)
    return {k:tuple(v)for k,v in sorted(d.items())}
def entropy(slots,field):
    return -sum((len(v)/len(slots))*math.log2(len(v)/len(slots))for v in parts(slots,field).values())
def fields(slots):
    return [i for i in range(len(slots[0]))if len(parts(slots,i))>1]if len(slots)>1 else []
def planner(slots,mode='expected'):
    slots=canonical(slots);require(mode in('expected','minimax','entropy','fixed'),'explicit clarification objective')
    @lru_cache(None)
    def opt(s):
        if len(s)<=1:return (0.,0,None)
        choices=[]
        for i in fields(s):
            buckets=parts(s,i);cost=[(v,opt(v))for v in buckets.values()]
            exp=1+sum(len(v)/len(s)*z[0]for v,z in cost);worst=1+max(z[1]for _,z in cost)
            choices.append((exp,worst,i))
        require(choices,'distinct candidates must have a separating field')
        if mode=='expected':return min(choices,key=lambda z:(z[0],z[1],z[2]))
        if mode=='minimax':return min(choices,key=lambda z:(z[1],z[0],z[2]))
        if mode=='entropy':return min(choices,key=lambda z:(-entropy(s,z[2]),max(len(v)for v in parts(s,z[2]).values()),z[2]))
        return min(choices,key=lambda z:z[2])
    if len(slots)<=1:return dict(status='resolved'if slots else 'no_candidates',field=None,choices=[],expected_questions=0.,worst_questions=0)
    e,w,i=opt(slots);return dict(status='ask_field',field=i,choices=list(parts(slots,i)),expected_questions=e,worst_questions=w,information_gain=entropy(slots,i),candidate_count=len(slots),execution_authority=False)
def explicit_context_alternatives(text,known):
    # No fuzzy identity guessing. Context labels must exactly match observed
    # alternatives; optional shared literal suffix ("north or east archive").
    if type(text)is not str or ' or 'not in text:return ()
    seg=text.split(' or ');require(2<=len(seg)<=8,'bounded explicit alternatives')
    last=seg[-1];suffix=' '.join(last.split()[1:]);known=set(known);out=[]
    for z in seg:
        candidates={z} & known
        if suffix and not z.endswith(' '+suffix):candidates|={z+' '+suffix}&known
        if len(candidates)!=1:return ()
        out.append(next(iter(candidates)))
    return tuple(sorted(set(out)))if len(set(out))>1 else ()
