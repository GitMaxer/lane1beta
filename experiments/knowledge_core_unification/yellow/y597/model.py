"""Prequential source-free actual stock route propensity, no authority."""
from itertools import combinations
import numpy as np
PAIRS=tuple(combinations(range(4),2));P=np.array([[float(z in pair) for z in range(4)] for pair in PAIRS]);ALPHA=1.
GRID=tuple((eta,temp) for eta in (.02,.1,.3) for temp in (.5,1.,2.))
L2=.001

def require(c,m):
    if not c:raise ValueError(m)

def label(active):
    require(len(active)==2 and len(set(active))==2 and all(type(z) is int and 0<=z<4 for z in active),'native top2 pair');return PAIRS.index(tuple(sorted(active)))

class History:
    def __init__(self):self.ema=np.full((3,4),.5);self.last=6
    def features(self,pre):
        require(pre['phase']=='awake' and len(pre['atp'])==len(pre['ado'])==len(pre['previous_load'])==len(pre['previous_ca_by_zone'])==4,'actual previous awake resources')
        a=np.array(pre['atp']);b=np.array(pre['ado']);l=np.log1p(np.array(pre['previous_load']));c=np.log1p(np.array(pre['previous_ca_by_zone']));require(np.isfinite([a,b,l,c]).all(),'finite previous resources')
        z=np.vstack([a-a.mean(),b-b.mean(),l-l.mean(),c-c.mean(),self.ema-.5]);values=P@z.T
        # Zone pair means, fixed categorical previous actual pair; no label features.
        past=np.zeros((6,7*6));past[np.arange(6),self.last*6+np.arange(6)]=1
        return np.hstack([values,np.eye(6),past])
    def advance(self,y):
        require(type(y) is int and 0<=y<6,'actual pair label');rates=np.array([1.,.25,.0625])[:,None];self.ema=(1-rates)*self.ema+rates*P[y];self.last=y

def softmax(x):
    z=np.exp(x-np.max(x));return z/z.sum()

class Gibbs:
    def __init__(self,eta,temp,w=None):self.eta=eta;self.temp=temp;self.w=np.zeros(55) if w is None else w.copy()
    def predict(self,x):return softmax(x@self.w/self.temp)
    def advance(self,x,p,y):self.w=(1-self.eta*L2)*self.w+self.eta*(x[y]-p@x)/self.temp

class Counts:
    def __init__(self,kind,counts=None):self.kind=kind;self.counts=(np.ones((7,6))*ALPHA if kind=='markov' else np.ones(6)*ALPHA) if counts is None else counts.copy()
    def predict(self,h):
        v=self.counts[h.last] if self.kind=='markov' else self.counts;return v/v.sum()
    def advance(self,h,y):
        if self.kind=='markov':self.counts[h.last,y]+=1
        else:self.counts[y]+=1

def score(p,y):
    require(p.shape==(6,) and np.all(p>0) and np.isfinite(p).all(),'finite positive pair probability');return (-float(np.log(p[y])),float(np.sum((p-np.eye(6)[y])**2)),int(np.argmax(p)==y))

def summarize(v):
    a=np.asarray(v);return dict(rows=len(v),nll=float(a[:,0].mean()),brier=float(a[:,1].mean()),top1=int(a[:,2].sum()))

def run_owner(rows,eta,temp,start_w=None,baselines=None,freeze=False):
    h=History();model=Gibbs(eta,temp,start_w);b1=Counts('empirical',baselines[0] if baselines else None);b2=Counts('markov',baselines[1] if baselines else None);scores={k:[] for k in ('uniform','empirical','markov','gibbs')}
    for r in rows:
        x=h.features(r['pre']);p=model.predict(x);p1=b1.predict(h);p2=b2.predict(h);y=label(r['active'])
        for k,v in [('uniform',np.ones(6)/6),('empirical',p1),('markov',p2),('gibbs',p)]:scores[k].append(score(v,y))
        if not freeze:model.advance(x,p,y)
        b1.advance(h,y);b2.advance(h,y);h.advance(y)
    return scores,model.w,b1.counts,b2.counts
