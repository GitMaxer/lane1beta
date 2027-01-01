"""Exact dyadic/rational prequential transition memory. Predictions are
source-free opportunities, not qualified prospective physical actions.
Observed label must come from next actual committed stock frame.
"""
from fractions import Fraction as F
from dataclasses import dataclass
import math
from experiments.knowledge_core_unification.yellow.y485.online import digest,pair,unpair
from experiments.knowledge_core_unification.yellow.y557.plan import events
MASKS=tuple(i for i in range(16) if i.bit_count()<=2);N=len(MASKS);Q=65536
GRID=tuple((m,lam) for m in ('markov','phase','second') for lam in (F(1),F(7,8),F(31,32)))
PRIOR=F(1,N)
def q16(v):
 if len(v)!=N or any(x<=0 for x in v) or sum(v,F(0))!=1:raise ValueError('positive normalized exact probabilities')
 exact=[x*(Q-N) for x in v];u=[1+x.numerator//x.denominator for x in exact]
 spare=Q-sum(u)
 for i in sorted(range(N),key=lambda j:(-(exact[j]-(u[j]-1)),j))[:spare]:u[i]+=1
 assert sum(u)==Q and min(u)>0;return tuple(u)
def normal(v):
 total=sum(v,F(0));return tuple(x/total for x in v)
def mask(f):return sum(1<<z for z,v in enumerate(events(f,f['tick'],4,2)) if v)
def active_mask(f):return sum(1<<z for z in f['active'])
class State:
 def __init__(self,owner,tick,mode,lam):
  if not isinstance(owner,str) or len(owner)!=64 or type(tick) is not int or tick<1 or mode not in ('markov','phase','second','iid','uniform','persist') or lam not in (F(1),F(7,8),F(31,32)):raise ValueError('fixed owner/clock/mode')
  self.owner=owner;self.next_tick=tick;self.mode=mode;self.lam=lam;self.prior=[];self.global_hist=None;self.hist={};self.chain=digest([owner,tick,mode,pair(lam)]);self.updates=0
 def context(self):
  if not self.prior:return None
  if self.mode=='markov':return (self.prior[-1][0],)
  if self.mode=='phase':return (self.prior[-1][0],self.prior[-1][1])
  if self.mode=='second':return tuple(x[0] for x in self.prior[-2:])
  return None
 def decay(self,h):
  if h is None:return (F(0),)*N
  t,v=h;assert t<self.next_tick
  return tuple(x*self.lam**(self.next_tick-t) for x in v)
 def predict(self):
  i=self.next_tick;base=normal(tuple(x+PRIOR for x in self.decay(self.global_hist)));ctx=self.context()
  if self.mode=='uniform':p=(PRIOR,)*N
  elif self.mode=='persist':
   p=tuple(F(1,4)*PRIOR+F(3,4)*int(m==self.prior[-1][0]) for m in MASKS) if self.prior else (PRIOR,)*N
  elif self.mode=='iid' or ctx is None:p=base
  else:p=normal(tuple(x+2*y for x,y in zip(self.decay(self.hist.get(ctx)),base,strict=True)))
  u=q16(p)
  o=dict(owner=self.owner,tick=i,mode=self.mode,retention=pair(self.lam),context=ctx,chain=self.chain,units=u,physical_authority=False)
  return dict(o,sha=digest(o))
 def observe(self,owner,f,prediction,*,kind):
  if kind!='committed_stock' or owner!=self.owner or f['tick']!=self.next_tick or prediction!=self.predict():raise ValueError('only exact next actual committed stock label after prediction')
  k=mask(f);a=active_mask(f);idx=MASKS.index(k);ctx=self.context()
  def updated(h):
   v=self.decay(h);return (self.next_tick,tuple(x+int(j==idx) for j,x in enumerate(v)))
  self.global_hist=updated(self.global_hist)
  if ctx is not None:self.hist[ctx]=updated(self.hist.get(ctx))
  self.prior=(self.prior+[(k,a)])[-2:];self.chain=digest([self.chain,prediction['sha'],digest(f),k,a,self.next_tick]);self.next_tick+=1;self.updates+=1
  return k
def evaluate(owner,frames,mode,lam):
 s=State(owner,frames[0]['tick'],mode,lam);ll=[];br=[];exact=0;zs=[];tr=[]
 for f in frames:
  pred=s.predict();k=s.observe(owner,f,pred,kind='committed_stock');idx=MASKS.index(k);p=[u/Q for u in pred['units']]
  ll.append(-math.log(p[idx]));br.append(sum((v-int(i==idx))**2 for i,v in enumerate(p)));exact+=int(MASKS[max(range(N),key=lambda i:(p[i],-i))]==k)
  zs.append(sum(abs(sum(p[j] for j,m in enumerate(MASKS) if m&(1<<z))-int(bool(k&(1<<z)))) for z in range(4))/4)
  tr.append([pred['sha'],k])
 return dict(observed=len(frames),nll=sum(ll)/len(ll),brier=sum(br)/len(br),top_exact=exact,zone_mae=sum(zs)/len(zs),trace_sha=digest(tr),final_chain=s.chain,physical_authority=False)
