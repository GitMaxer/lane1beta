"""M167 source-calibrated numeric goal operator candidate.
Native token vectors only. Ordered recurrent landmarks and anonymous
content slots; no token strings/IDs at inference, no authority to select
a goal. Explicit positive marker required for generalization. Unknown
form or unsupported scope abstains. A positive operator is not proof of
lexical semantics or physical execution permission.
"""
from dataclasses import dataclass
from hashlib import sha256
from collections import defaultdict,Counter
import numpy as np
def fp(views):
    x=np.asarray(views,dtype='<f4')
    if x.ndim!=2 or x.shape[1]!=64 or not 1<=len(x)<=64 or not np.isfinite(x).all() or np.any(np.linalg.norm(x,axis=1)<1e-12):raise ValueError('bounded native token views')
    return tuple(sha256(row.tobytes()).hexdigest() for row in x)
@dataclass(frozen=True)
class GoalExample:
    group:str
    source:str
    views:tuple
    observed:str
    def __post_init__(self):
        if type(self.group)is not str or not self.group or type(self.source)is not str or len(self.source)!=64 or self.observed not in ('positive','negative','multi','unknown'):raise ValueError('observed operator source')
        fp(self.views)
def signature(tokens,known,*,length=False):
    out=[]
    for f in tokens:
        z=f if f in known else '*'
        if z=='*' and out and (out[-1]=='*' or out[-1].startswith('*:')):
            if length:
                n=int(out[-1].split(':')[1])+1;out[-1]=f'*:{min(n,8)}'
        else:out.append('*:1' if length and z=='*' else z)
    return tuple(out)
@dataclass(frozen=True)
class GoalOperatorModel:
    known:frozenset
    rules:tuple
    length:bool
    def predict(self,views):
        sig=signature(fp(views),self.known,length=self.length)
        # Anonymous content-only positive shape has no independent
        # operator evidence. A lexical receipt may be separate authority.
        if not any(z in self.known for z in sig):return 'unknown'
        return dict(self.rules).get(sig,'unknown')
def fit(train,cal,*,length=False,min_groups=4):
    train,cal=tuple(train),tuple(cal)
    if not train or not cal or set(x.group for x in train)&set(x.group for x in cal) or len({x.source for x in train+cal})!=len(train)+len(cal):raise ValueError('independent source groups')
    groups=defaultdict(set)
    for r in train:
        for f in set(fp(r.views)):groups[f].add(r.group)
    # Landmarks recur across many independent predicates; content
    # identities do not recur across groups.
    known=frozenset(f for f,g in groups.items() if len(g)>=max(min_groups,len(set(r.group for r in train))//2))
    hits=defaultdict(lambda:defaultdict(set))
    for r in train:
        z=signature(fp(r.views),known,length=length)
        if any(f in known for f in z):hits[z][r.observed].add(r.group)
    provisional={s:next(iter(v)) for s,v in hits.items() if len(v)==1 and len(next(iter(v.values())))>=min_groups and next(iter(v))!='unknown'}
    checks=defaultdict(lambda:[0,0])
    for r in cal:
        z=signature(fp(r.views),known,length=length)
        if z in provisional:checks[z][int(provisional[z]!=r.observed)]+=1
    rules=tuple(sorted((s,v) for s,v in provisional.items() if checks[s][0]>0 and checks[s][1]==0))
    return GoalOperatorModel(known,rules,length)
