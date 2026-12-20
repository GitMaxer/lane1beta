"""Consequence-guided order-pair acquisition (diagnostic, not native plasticity).
One external clock, pre-outcome immutable eligibility, one outstanding receipt.
Dense candidate arrays only during acquisition. Outcomes are trusted driver
receipts, not predictions or virtual reconstruction. No class selection here.
"""
from dataclasses import dataclass
import numpy as np

@dataclass(frozen=True)
class Outcome:
    episode: int
    tick: int
    label: int

class ConsequenceGenesis:
    def __init__(self,width,*,budget=6,horizon=96,threshold=.18,start_tick=0,max_receipts=128,min_each=3,min_class=2,min_score=.15):
        if (type(width)is not int or not 2<=width<=256 or type(budget)is not int or not 1<=budget<=width*(width-1)//2 or type(horizon)is not int or not 1<=horizon<=4096 or type(start_tick)is not int or not 0<=start_tick<2**63-1 or type(max_receipts)is not int or not 4<=max_receipts<=4096 or type(min_each)is not int or min_each<1 or type(min_class)is not int or min_class<1 or not np.isfinite(threshold) or not 0<threshold<=1 or not np.isfinite(min_score) or not 0<=min_score<=2):raise ValueError('policy')
        self.start_tick=start_tick;self.width=width;self.budget=budget;self.horizon=horizon;self.threshold=threshold;self.next_tick=start_tick;self.max_receipts=max_receipts;self.min_each=min_each;self.min_class=min_class;self.min_score=min_score
        self.last=np.full(width,-1,np.int64);self.release=np.zeros(width);self.a,self.b=np.triu_indices(width,1)
        n=len(self.a);self.sums=np.zeros((2,2,n),np.int32);self.n=np.zeros((2,2),np.int32);self.directions=np.zeros((2,n),np.int32);self.pending=None;self.last_episode=-1;self.last_outcome=-1;self.receipts=0;self.candidate_visits=0;self.graph=None
    def step(self,tick,events,release):
        x=np.asarray(events);r=np.asarray(release,dtype=float)
        if self.graph is not None or type(tick)is not int or tick!=self.next_tick or tick>=2**63-1 or x.shape!=(self.width,) or not np.isin(x,[0,1]).all() or r.shape!=x.shape or not np.all(np.isfinite(r)&(r>=0)&(r<=1)):raise ValueError('clock/events/release')
        x=x.astype(bool);self.last[x]=tick;self.release[x]=r[x];stale=(self.last>=0)&(tick-np.maximum(self.last,0)>self.horizon);self.last[stale]=-1;self.release[stale]=0;self.next_tick+=1
    def commit(self,episode):
        if self.graph is not None or self.pending is not None or self.receipts>=self.max_receipts or type(episode)is not int or episode<=self.last_episode or self.next_tick<=self.last_outcome or self.next_tick<=self.start_tick:raise ValueError('commit')
        a,b=self.a,self.b;ok=(self.last[a]>=0)&(self.last[b]>=0)&(self.release[a]*self.release[b]>=self.threshold)
        z=np.where(ok,np.sign(self.last[b]-self.last[a]),0).astype(np.int8);z.setflags(write=False)
        self.pending=(episode,self.next_tick-1,z);self.last_episode=episode;self.candidate_visits+=len(z)
    def resolve(self,outcome):
        if type(outcome)is not Outcome or self.pending is None:raise ValueError('external outcome required')
        ep,t,z=self.pending
        if type(outcome.episode)is not int or outcome.episode!=ep or type(outcome.tick)is not int or outcome.tick<=t or outcome.tick<=self.last_outcome or outcome.tick>self.next_tick or type(outcome.label)is not int or outcome.label not in (0,1):raise ValueError('outcome chronology')
        # alternating chronological blocks are supplied by receipt index parity;
        # two interleaved partitions, not independent trajectories.
        split=self.receipts%2;y=outcome.label;self.sums[split,y]+=z;self.n[split,y]+=1;self.directions[0]+=(z==1);self.directions[1]+=(z==-1);self.receipts+=1;self.last_outcome=outcome.tick;self.pending=None
    def freeze(self,mode='consequence',seed=0):
        if self.pending is not None or self.graph is not None or not self.receipts or mode not in ('consequence','frequency','random'):raise ValueError('freeze')
        eligible=np.flatnonzero(self.directions.min(0)>=self.min_each)
        contrast=self.sums[:,1]/np.maximum(self.n[:,1,None],1)-self.sums[:,0]/np.maximum(self.n[:,0,None],1)
        score=np.where(contrast[0]*contrast[1]>0,np.abs(contrast).min(0),0.)
        if mode=='consequence':
            good=eligible[score[eligible]>=self.min_score] if (self.n>=self.min_class).all() else []
            ranked=sorted(good,key=lambda i:(-score[i],-int(self.directions[:,i].min()),int(i)))
        elif mode=='frequency':ranked=sorted(eligible,key=lambda i:(-int(self.directions[:,i].min()),int(i)))
        else:ranked=np.random.default_rng(seed).permutation(eligible).tolist()
        ids=ranked[:self.budget];self.graph=tuple((int(self.a[i]),int(self.b[i])) for i in ids)
        audit=dict(mode=mode,receipts=self.receipts,eligible=len(eligible),candidate_visits=self.candidate_visits,class_counts=self.n.tolist(),scores=[float(score[i]) for i in ids],directions=[self.directions[:,i].tolist() for i in ids],graph=self.graph,acquisition_array_bytes=sum(x.nbytes for x in (self.a,self.b,self.sums,self.n,self.directions)))
        self.a=self.b=self.sums=self.n=self.directions=None
        return self.graph,audit
