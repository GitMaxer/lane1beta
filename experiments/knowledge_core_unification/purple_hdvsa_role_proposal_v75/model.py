"""Source-only role suggestion; no fact/source authority or learned native parser."""
from dataclasses import dataclass
import hashlib
import numpy as np
import torch

ROLES=('AGENT','RECIPIENT')
def req(ok,msg):
    if not ok:raise ValueError(msg)
@dataclass(frozen=True)
class Frame:
    voice:str
    verb:int
    spans:tuple
    positions:tuple
    ids:tuple

class Grammar:
    """Explicit bounded two-slot syntax inductive bias derived from source maps.
    Detect unoriented slots first; orientation learned only in proposal models.
    """
    def __init__(self,map_samples,forbidden):
        # Actual source correspondences carry masked active/passive patterns.
        a,p=map_samples[0]
        self.start=a[0];self.end=a[-1];self.det=a[-3]
        self.aux=p[2];self.by=p[4]
        req(a==[self.start,None,a[2],self.det,None,self.end],'active source map shape')
        req(p==[self.start,None,self.aux,p[3],self.by,self.det,None,self.end],'passive source map shape')
        for q,z in map_samples:
            req(q==[self.start,None,q[2],self.det,None,self.end] and z==[self.start,None,self.aux,z[3],self.by,self.det,None,self.end],'shared source structural anchors')
        self.forbidden=set(forbidden)|{self.start,self.end,self.det,self.aux,self.by}
    def detect(self,ids):
        ids=tuple(ids)
        if len(ids)<6 or len(ids)>18 or ids[0]!=self.start or ids[-1]!=self.end or self.end in ids[:-1]:return None
        # Exact two-spans only, one verb slot, one determiner, no coordination,
        # explicit negation and unsupported punctuation in noun spans.
        centers=[i for i in range(2,len(ids)-1) if ids[i]==self.det]
        if len(centers)!=1:return None
        d=centers[0]
        if d>=5 and ids[d-3]==self.aux and ids[d-1]==self.by:
            voice='passive';verb=ids[d-2];p=(tuple(range(1,d-3)),tuple(range(d+1,len(ids)-1)))
        else:
            voice='active';verb=ids[d-1];p=(tuple(range(1,d-1)),tuple(range(d+1,len(ids)-1)))
        spans=tuple(tuple(ids[i] for i in pos) for pos in p)
        if verb in self.forbidden or any(not 1<=len(s)<=4 or any(t in self.forbidden for t in s) for s in spans):return None
        return Frame(voice,verb,spans,p,ids)

def key(seed,label,dim=2048):
    h=hashlib.sha256(f'{seed}:{label}'.encode()).digest()
    rng=np.random.default_rng(int.from_bytes(h[:8],'little'));return rng.choice([-1.,1.],size=dim).astype(np.float32)

class RoleHDC:
    """Prototype vectors from observed source direction labels, no answer IDs."""
    def __init__(self,enc,grammar,seed,kind):
        self.enc=enc;self.grammar=grammar;self.seed=seed;self.kind=kind
        self.cache={};self.protos={};self.margin=None
    def code(self,t):
        if t not in self.cache:
            if type(t) is int:
                x=self.enc.encode_token_id(t).numpy().astype(np.float32);self.cache[t]=2*x-1
            else:self.cache[t]=key(self.seed,t)
        return self.cache[t]
    def features(self,f,index):
        req(index in (0,1),'slot index')
        # Candidate marker is not a role label. Structural model masks all
        # lexical material; lexical control leaves verb and other span tokens.
        slots={p[0]:(j,p) for j,p in enumerate(f.positions)}
        seq=[];i=0
        verb_pos=(f.positions[0][-1]+1 if f.voice=='active' else f.positions[0][-1]+2)
        while i<len(f.ids):
            if i in slots:
                j,p=slots[i]
                if j==index or self.kind=='structural':
                    seq.append('query-span' if j==index else 'other-span')
                else:
                    seq.extend(f.ids[t] for t in p)
                i=p[-1]+1;continue
            if self.kind=='structural' and i==verb_pos:seq.append('verb-slot')
            else:seq.append(f.ids[i])
            i+=1
        z=np.zeros(2048,dtype=np.float32)
        for j,t in enumerate(seq):
            z+=np.roll(self.code(t),17*j)*key(self.seed,'position-'+str(j))
        return z/np.linalg.norm(z)
    def fit(self,examples,shuffle=False):
        items=[(f,j,r) for f,labels in examples for j,r in enumerate(labels)]
        labels=[r for _,_,r in items]
        if shuffle:
            rng=np.random.default_rng(self.seed+917);labels=[labels[i] for i in rng.permutation(len(labels))]
        for r in ROLES:
            z=np.stack([self.features(f,j) for (f,j,_),label in zip(items,labels) if label==r]).sum(0)
            req(float(np.linalg.norm(z))>0,'empty prototype');self.protos[r]=z/np.linalg.norm(z)
    def scores(self,f,index):
        feat=self.features(f,index);return tuple(float(feat@self.protos[r]) for r in ROLES)
    def calibrate(self,examples):
        margins=[]
        for f,labels in examples:
            for j,r in enumerate(labels):
                z=self.scores(f,j);k=ROLES.index(r);margins.append(z[k]-z[1-k])
        # Predeclared rule, not fit on held examples. A failing cal is a no-go.
        self.margin=.5*min(margins) if min(margins)>0 else None
        return dict(min_signed_margin=min(margins),threshold=self.margin,cal_slots=len(margins))
    def propose(self,frame):
        if frame is None or self.margin is None:return None
        roles=[]
        for i in range(2):
            a,b=self.scores(frame,i)
            if abs(a-b)<self.margin:return None
            roles.append(ROLES[int(b>a)])
        if set(roles)!=set(ROLES):return None
        return {r:frame.spans[i] for i,r in enumerate(roles)}
