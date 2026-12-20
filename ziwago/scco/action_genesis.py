"""I-35: bounded action-conditioned order acquisition, trusted external receipts.
An action changes a toy world, not a supervised label. No native weight writes.
Randomization test is a global-null diagnostic, not general causal identification.
"""
from dataclasses import dataclass
from itertools import combinations
import numpy as np

@dataclass(frozen=True)
class ActionOutcome:
    episode: int
    tick: int
    action: int
    reward: int

class Trace:
    def __init__(self,width,start_tick=0,horizon=96,threshold=.18):
        if type(width)is not int or width<2 or type(start_tick)is not int or start_tick<0 or type(horizon)is not int or horizon<1 or not 0<threshold<=1:raise ValueError('trace policy')
        self.width=width;self.next_tick=start_tick;self.horizon=horizon;self.threshold=threshold
        self.last=np.full(width,-1,np.int64);self.release=np.zeros(width)
    def step(self,tick,events,release):
        x=np.asarray(events);r=np.asarray(release,float)
        if type(tick)is not int or tick!=self.next_tick or tick>=2**63-1 or x.shape!=(self.width,) or not np.isin(x,[0,1]).all() or r.shape!=x.shape or not np.all(np.isfinite(r)&(r>=0)&(r<=1)):raise ValueError('trace input')
        x=x.astype(bool);self.last[x]=tick;self.release[x]=r[x];self.next_tick+=1
    def order(self,pairs):
        if not len(pairs):return np.empty(0,np.int8)
        a,b=np.asarray(pairs,dtype=int).T;ok=(self.last[a]>=0)&(self.last[b]>=0)&(self.next_tick-1-self.last[a]<self.horizon)&(self.next_tick-1-self.last[b]<self.horizon)&(self.release[a]*self.release[b]>=self.threshold)
        return np.where(ok,np.sign(self.last[b]-self.last[a]),0).astype(np.int8)
    def features(self):
        age=self.next_tick-1-self.last;valid=(self.last>=0)&(age<self.horizon)
        return np.stack([valid&(age>=l)&(age<h) for l,h in ((0,12),(12,36),(36,self.horizon))]).ravel().astype(np.uint8),np.where(valid,1-age/self.horizon,0.)
    def copy(self):
        o=Trace(self.width,self.next_tick,self.horizon,self.threshold);o.last=self.last.copy();o.release=self.release.copy();return o

class ActionGenesis:
    def __init__(self,pairs,*,budget=6,capacity=512,min_cell=2):
        self.pairs=tuple(tuple(p) for p in pairs)
        if not 1<=len(self.pairs)<=512 or len(set(self.pairs))!=len(self.pairs) or any(len(p)!=2 or any(type(i)is not int for i in p) or not 0<=p[0]<p[1] for p in self.pairs) or type(budget)is not int or not 1<=budget<=6 or type(capacity)is not int or not 4<=capacity<=4096 or type(min_cell)is not int or min_cell<1:raise ValueError('bank policy')
        self.budget=budget;self.capacity=capacity;self.min_cell=min_cell;self.pending=None;self.rows=[];self.last_ep=-1;self.last_tick=-1;self.frozen=False
    def commit(self,episode,tick,action,states):
        z=np.asarray(states)
        if self.frozen or self.pending is not None or len(self.rows)>=self.capacity or type(episode)is not int or episode<=self.last_ep or type(tick)is not int or tick<=self.last_tick or type(action)is not int or action not in (0,1) or z.shape!=(len(self.pairs),) or not np.isin(z,[-1,0,1]).all():raise ValueError('commit')
        z=z.astype(np.int8,copy=True);z.setflags(write=False);self.pending=(episode,tick,action,z)
    def resolve(self,receipt):
        if type(receipt)is not ActionOutcome or self.pending is None:raise ValueError('external outcome required')
        ep,t,a,z=self.pending
        if any(type(v)is not int for v in (receipt.episode,receipt.tick,receipt.action,receipt.reward)) or receipt.episode!=ep or receipt.action!=a or receipt.tick<=t or receipt.reward not in (0,1):raise ValueError('receipt mismatch')
        self.rows.append((z,a,receipt.reward));self.last_ep=ep;self.last_tick=receipt.tick;self.pending=None
    def freeze(self,seed,permutations=199):
        if self.pending is not None or self.frozen or not self.rows:raise ValueError('freeze')
        z,a,y=map(np.asarray,zip(*self.rows));plans,audit=select(z,a,y,self.pairs,seed,budget=self.budget,min_cell=self.min_cell,permutations=permutations);self.rows.clear();self.frozen=True;return plans,audit

def select(z,a,y,pairs,seed,*,budget=6,min_cell=2,permutations=199):
    """Two interleaved partitions, supported action x order cells, max null.
    Reward shuffle within action/partition; assumes exchangeability under null.
    Returns indices into same bounded candidate pool, not fitted output weights.
    """
    z=np.asarray(z);a=np.asarray(a);y=np.asarray(y);n,m=z.shape
    if not (len(pairs)==m and a.shape==y.shape==(n,) and n>=4 and np.isin(z,[-1,0,1]).all() and np.isin(a,[0,1]).all() and np.isin(y,[0,1]).all() and type(permutations)is int and 19<=permutations<=999):raise ValueError('selection data')
    rng=np.random.default_rng(seed);part=np.arange(n)%2
    py=np.tile(y,(permutations+1,1)).astype(float)
    for i in range(1,len(py)):
        for b in (0,1):
            for k in (0,1):
                ids=np.flatnonzero((part==b)&(a==k));py[i,ids]=rng.permutation(y[ids])
    contrasts=[];assocs=[];support=np.ones(m,bool);products=0
    for b in (0,1):
        contrast=np.zeros((len(py),m));assoc=np.zeros(m)
        for k in (0,1):
            for s in (-1,1):
                mask=((part==b)&(a==k))[:,None]&(z==s);cnt=mask.sum(0);support&=cnt>=min_cell
                contrast+=(2*k-1)*s*(py@mask.astype(float))/np.maximum(cnt,1);products+=len(py)*n*m
        for s in (-1,1):
            mask=(part==b)[:,None]&(z==s);cnt=mask.sum(0);assoc+=s*(y@mask)/np.maximum(cnt,1)
        contrasts.append(contrast);assocs.append(assoc)
    d,e=contrasts;score=np.where(d*e>0,np.minimum(np.abs(d),np.abs(e)),0.);score[:,~support]=0
    maxima=score[1:].max(1);p=(1+(maxima[:,None]>=score[0][None,:]-1e-12).sum(0))/(permutations+1)
    good=np.flatnonzero(support&(score[0]>=.3));guided=sorted(good,key=lambda i:(-score[0,i],int(i)))[:budget];strict=[i for i in guided if p[i]<=.05]
    f=np.minimum((z==1).sum(0),(z==-1).sum(0));freq=sorted(np.flatnonzero(f>=2),key=lambda i:(-f[i],int(i)))[:budget]
    d,e=assocs;assoc=np.where(d*e>0,np.minimum(np.abs(d),np.abs(e)),0.);association=sorted(np.flatnonzero((f>=2)&(assoc>=.15)),key=lambda i:(-assoc[i],int(i)))[:budget]
    shuffled=sorted(np.flatnonzero(support&(score[1]>=.3)),key=lambda i:(-score[1,i],int(i)))[:budget]
    plans={k:tuple(int(i) for i in v) for k,v in dict(guided=guided,strict=strict,frequency=freq,association=association,shuffled=shuffled,random=rng.permutation(np.flatnonzero(f>=2))[:budget]).items()}
    audit=dict(receipts=n,candidates=m,candidate_visits=n*m,supported=int(support.sum()),permutations=permutations,scalar_products=products,receipt_bytes=z.nbytes+a.nbytes+y.nbytes,selected={k:[list(pairs[i]) for i in v] for k,v in plans.items()},guided_scores=[float(score[0,i]) for i in guided],guided_p=[float(p[i]) for i in guided])
    return plans,audit

class ValueHead:
    """One scalar reward predictor conditioned on proposed action; no class label.
    Regularized fit from randomized external receipts; fixed during evaluation.
    """
    def __init__(self,x,a,y,penalty=.1):
        x=np.asarray(x,float);a=np.asarray(a);y=np.asarray(y,float)
        if x.ndim!=2 or len(x)<2 or a.shape!=(len(x),) or y.shape!=(len(x),) or not np.isfinite(x).all() or not np.isin(a,[0,1]).all() or not np.isin(y,[0,1]).all() or penalty<=0:raise ValueError('fit')
        self.mu=x.mean(0);self.sd=np.maximum(x.std(0),.2);d=self.design(x,a);self.w=d.T@np.linalg.solve(d@d.T+np.eye(len(d))*len(d)*penalty,y-.5)
    def design(self,x,a):
        z=np.clip((np.asarray(x,float)-self.mu)/self.sd,-5,5);a=np.asarray(a,dtype=float)*2-1;return np.c_[np.ones(len(z)),a,z,z*a[:,None]]
    def predict(self,x,a):return np.clip(.5+self.design(x,a)@self.w,.01,.99)
    def action(self,x):
        x=np.atleast_2d(x);return (self.predict(x,np.ones(len(x),int))>self.predict(x,np.zeros(len(x),int))).astype(int)

def ips(action,logged,reward):
    """Known randomized behavior propensity .5; not bounded to [0,1]."""
    return float(np.mean(2*(np.asarray(action)==np.asarray(logged))*np.asarray(reward)))

class DoorWorld:
    """One actual action per episode; exogenous order and uniform draw hidden from policy.
    An action opens door probabilistically; null condition ignores action.
    """
    def __init__(self,states,uniforms,*,null=False,reverse=False):
        self.states=np.asarray(states,int).copy();self.uniforms=np.asarray(uniforms,float).copy();self.null=null;self.reverse=reverse;self.next=0;self.open=False
        if self.states.ndim!=1 or self.uniforms.shape!=self.states.shape or not np.isin(self.states,[0,1]).all() or not np.all((self.uniforms>=0)&(self.uniforms<1)):raise ValueError('world')
    def act(self,episode,action,tick):
        if type(episode)is not int or episode!=self.next or episode>=len(self.states) or type(action)is not int or action not in (0,1) or type(tick)is not int or tick<0:raise ValueError('world action')
        correct=action==(int(self.states[episode])^int(self.reverse));p=.5 if self.null else (.9 if correct else .1)
        self.open=bool(self.uniforms[episode]<p);self.next+=1;return ActionOutcome(episode,tick,action,int(self.open))
