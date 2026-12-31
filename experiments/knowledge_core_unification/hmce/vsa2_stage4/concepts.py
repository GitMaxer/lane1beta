"""Compositional typed source producer; preserve whole alternatives.
Supervised local span heads learn facet/family/scope, not target answers.
Source delimiters, alternative masses and optional ordinal levels are declared
observations. General free-text parse discovery and factual authority are not
claimed. The same calibration gate is applied to novel and compositional text.
"""
from dataclasses import dataclass
from hashlib import blake2b
import numpy as np
from ..schema import LABELS
from ..vsa2_stage3.corpus import TRIADS
from ..vsa2_stage3.distributed import freeze,hashparts
from ..vsa2_stage3.producer import normalized

HASH_DIM=1536
MODES=('stock64','ordered256','lexical1536','hybrid1792')

def hash_index(s):
    z=int.from_bytes(blake2b(s.encode(),digest_size=8).digest(),'little')
    return z%HASH_DIM,1. if z>>63 else -1.

def lexical(text,ids):
    # Raw BPE unigram/ordered bigram plus character 3/4-grams. No labels,
    # dictionaries, external models or expected output IDs at inference.
    v=np.zeros(HASH_DIM)
    tokens=[f'b:{i}' for i in ids]+[f'p:{a}:{b}' for a,b in zip(ids,ids[1:])]
    s=' '+text.lower()+' '
    toks=tokens+[f'c{k}:{s[j:j+k]}' for k in (3,4) for j in range(len(s)-k+1)]
    for t in toks:
        j,w=hash_index(t);v[j]+=w
    return normalized(v)

@dataclass(frozen=True)
class Head:
    coef:np.ndarray
    threshold:tuple|None
    mode:str
    train_pin:str
    @property
    def pin(self):return hashparts('hmce2.stage4.head',self.mode,self.coef,self.threshold,self.train_pin)
    def score(self,x):
        a=np.atleast_2d(x)
        if a.shape[1]!=self.coef.shape[0]-1 or not np.isfinite(a).all():raise ValueError("invalid input features")
        z=np.c_[a,np.ones(len(a))]@self.coef
        # Hierarchical factorization with joint residual. This pools semantic
        # support across scope states and scope support across categories.
        axis=z[:,:64]+.25*z[:,64:72][:,np.arange(64)//8]
        s=z[:,72:76]
        joint=axis[:,:,None]+.75*s[:,None,:]+.25*z[:,76:].reshape(-1,64,4)
        return joint.reshape(-1,256)
    def classify(self,x):
        s=self.score(x)[0];order=np.argsort(-s,kind='stable')
        j=int(order[0]);margin=float(s[j]-s[order[1]])
        ok=self.threshold is not None and float(s[j])>=self.threshold[0] and margin>=self.threshold[1]
        return dict(axis=j//4,state=j%4,admitted=bool(ok),score=float(s[j]),margin=margin,
            alternatives=tuple((int(i//4),int(i%4),float(s[i])) for i in order[:5]),model=self.pin)

def fit(x,y,groups,cal_x,cal_y,mode):
    x=np.asarray(x,float);y=np.asarray(y,int);cal_y=np.asarray(cal_y,int)
    if x.ndim!=2 or len(x)!=len(groups) or y.shape!=(len(x),) or np.any(y<0) or np.any(y>=256) or not np.isfinite(x).all():raise ValueError('supervised fit')
    _,i,n=np.unique(groups,return_inverse=True,return_counts=True)
    wt=1/np.sqrt(n[i]);a=np.c_[x,np.ones(len(x))]
    targ=np.c_[np.eye(64)[y//4],np.eye(8)[y//32],np.eye(4)[y%4],np.eye(256)[y]]
    a=a*wt[:,None];b=targ*wt[:,None]
    # dual regularized fit; avoids 1793-square solve. Labels only here.
    g=a@a.T+np.eye(len(a))*.045
    coef=freeze(a.T@np.linalg.solve(g,b),'<f4')
    p=Head(coef,None,mode,hashparts(x,y,tuple(groups)))
    s=p.score(cal_x);order=np.argsort(-s,axis=1,kind='stable');j=order[:,0];v=s[np.arange(len(s)),j];m=v-s[np.arange(len(s)),order[:,1]]
    eligible=[]
    for a0 in np.quantile(v,np.linspace(0,1,25)):
        for b0 in np.quantile(m,np.linspace(0,1,25)):
            sel=(v>=a0)&(m>=b0);n=int(sel.sum())
            if n>=16 and int((sel&(j==cal_y)).sum())/n>=.90:eligible.append((n,float(a0),float(b0)))
    return Head(coef,tuple(max(eligible)[1:]) if eligible else None,mode,p.train_pin)

@dataclass(frozen=True)
class Span:
    text:str
    level:int|None=None
    participant:str|None=None
    def __post_init__(self):
        if not self.text or self.level is not None and (type(self.level) is not int or not 0<=self.level<64):
            raise ValueError('span/observed ordinal')
        if self.participant is not None and self.participant not in self.text:raise ValueError('grounded participant absent')
@dataclass(frozen=True)
class Branch:
    name:str
    mass:float
    spans:tuple
    def __post_init__(self):
        if not self.name or not np.isfinite(self.mass) or not 0<self.mass<=1 or not self.spans or any(type(s) is not Span for s in self.spans):raise ValueError('source branch')
@dataclass(frozen=True)
class Hypothesis:
    name:str
    mass:float
    cells:tuple  # (axis, occupancy, observed level, participant, source SHA)
    missing:tuple
    status:str
@dataclass(frozen=True)
class Interpretation:
    hypotheses:tuple
    source_pin:str
    model_pin:str
    authority:bool=False
    @property
    def complete(self):return all(h.status=='proposed' for h in self.hypotheses)

def interpret(branches,head,features):
    branches=tuple(branches)
    if not 1<=len(branches)<=2 or len({b.name for b in branches})!=len(branches) or abs(sum(b.mass for b in branches)-1)>1e-12:
        raise ValueError('normalized source alternatives')
    result=[]
    for b in branches:
        cells=[];missing=[];seen=set()
        for span in b.spans:
            p=head.classify(features(span.text));j=p['axis']
            pin=hashparts(span.text,span.level,span.participant)
            if not p['admitted'] or j not in range(64) or p['state'] not in range(4) or j in seen:
                missing.append(pin)
                continue
            seen.add(j);cells.append((j,TRIADS[p['state']],span.level,span.participant,pin))
        result.append(Hypothesis(b.name,b.mass,tuple(cells),tuple(missing),'withheld' if missing else 'proposed'))
    # A missing branch stays in the source mixture with its original mass.
    return Interpretation(tuple(result),hashparts(tuple((b.name,b.mass,tuple((s.text,s.level,s.participant) for s in b.spans)) for b in branches)),head.pin)

def to_hkb_packet(i,grounded_query):
    """Pinned HKB alternatives v1 wire. Explicit observed levels only.
    All source alternatives kept. Never derive identity or target fields.
    Caller supplies independently grounded direction, not a predicted answer.
    """
    import json
    from ..schema import LABELS
    if type(i) is not Interpretation or not i.complete or i.authority:raise ValueError('incomplete/unauthorized interpretation')
    q=json.loads(grounded_query)
    if q.get('version')!='hkb.query.v2' or q.get('micro') or q.get('levels'):raise ValueError('grounded empty query required')
    q.pop('micro');q.pop('levels');q['version']='hkb.alternatives.v1';q['alternatives']=[]
    cue=np.zeros(64)
    for h in i.hypotheses:
        if any(c[2] is None for c in h.cells):raise ValueError('missing observed ordinal')
        row=dict(id=h.name,mass=h.mass,dependence='unknown',micro={},levels={})
        for axis,w,level,_,_ in h.cells:
            row['micro'][LABELS[axis]]=list(w);row['levels'][LABELS[axis]]=level
            cue[axis]+=h.mass*(w[2]-w[0])
        q['alternatives'].append(row)
    q['cue64']=cue.tolist()
    return json.dumps(q,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
