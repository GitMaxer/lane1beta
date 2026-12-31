"""Bounded morphology and HDC proposals; never source authority."""
from dataclasses import dataclass
from collections import defaultdict
from hashlib import sha256
import numpy as np

@dataclass(frozen=True)
class Proposal:
    status:str
    stem:str|None=None
    score:float|None=None
    fact_authority:bool=False
    execution_permitted:bool=False

def rule(base,form):
    n=0
    for a,b in zip(base,form):
        if a!=b:break
        n+=1
    return base[n:],form[n:]

def rules(pairs):
    support=defaultdict(set)
    for stem,form,sourcepair in pairs:
        rem,add=rule(stem,form)
        if add and len(rem)<=2 and len(add)<=5:support[(rem,add)].add(stem)
    return tuple(sorted(k for k,v in support.items() if len(v)>=2))
def edit(a,b):
    prev=list(range(len(b)+1))
    for i,x in enumerate(a,1):
        cur=[i]
        for j,y in enumerate(b,1):cur.append(min(cur[-1]+1,prev[j]+1,prev[j-1]+(x!=y)))
        prev=cur
    return 1-prev[-1]/max(len(a),len(b),1)

def hdc(a,seed):
    s=b'^'+a.encode()+b'$';out=np.zeros(512,np.float64)
    for n in (1,2,3):
        for i in range(len(s)-n+1):
            raw=sha256(str(seed).encode()+b'\0'+bytes([n])+s[i:i+n]).digest();g=np.random.default_rng(int.from_bytes(raw[:8],'little'));out+=g.choice((-1,1),512)*n
    return out/max(float(np.linalg.norm(out)),1e-12)

def rank(surface,stems,mode,seed,learned=()):
    if not surface.isascii() or not surface.isalpha() or not surface.islower():return []
    if mode=='rule':
        return [(1.,b) for b in stems if b==surface or any((b.endswith(r) if r else True) and (b[:-len(r)] if r else b)+a==surface for r,a in learned)]
    if mode=='edit':return sorted(((edit(surface,b),b) for b in stems),reverse=True)
    q=hdc(surface,seed);return sorted(((float(q@hdc(b,seed)),b) for b in stems),reverse=True)
def decide(r,threshold,gap):
    if not r:return Proposal('refused')
    r=sorted(r,reverse=True)
    if r[0][0]<threshold or len(r)>1 and r[0][0]-r[1][0]<gap:return Proposal('refused')
    return Proposal('hypothesis_only',r[0][1],r[0][0])
