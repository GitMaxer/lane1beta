"""Current native route-conditioned prequential event state.
Only actual prior native state and observed pre-current top2; no source
semantics, candidate or current after-event labels in either prediction."""
from fractions import Fraction as F
import math
import numpy as np
from experiments.knowledge_core_unification.yellow.y485.online import digest,unpack,pair
from experiments.knowledge_core_unification.yellow.y557.plan import events
Q=65536
GRID=tuple((m,lam) for m in ('gap','gap_spike','gap_own','gap_rank','phase') for lam in (F(1),F(7,8),F(31,32)))
def units(p):
 assert 0<p<1
 return min(Q-1,max(1,round(p*Q)))
def features(pre,prior,tick):
 active=tuple(pre['route']);assert len(active)==2 and len(set(active))==2
 assert prior['tick']==tick-1 and len(pre['last_active'])==4
 old=events(prior,prior['tick'],4,2);sp=unpack(prior['spikes'])
 out=[]
 for rank,z in enumerate(active):
  gap=tick-pre['last_active'][z];assert gap>=1
  age=1 if gap==1 else 2 if gap<=3 else 3
  n=int(sp[z].sum()) if z in prior['active'] else 0
  b=0 if n==0 else 1 if n<=4 else 2 if n<=16 else 3
  # Pre-route actual last-active and previous native source events only.
  assert np.array_equal(unpack(pre['previous'][str(z)]),sp[z] if gap==1 else np.zeros_like(sp[z]))
  out.append(dict(zone=z,rank=rank,age=age,spike_bucket=b,prior_own=int(old[z])))
 return out
def context(m,f):
 if m=='gap':return (f['age'],)
 if m=='gap_spike':return (f['age'],f['spike_bucket'])
 if m=='gap_own':return (f['age'],f['prior_own'])
 if m=='gap_rank':return (f['age'],f['rank'])
 if m=='phase':return (f['age'],f['rank'],f['prior_own'])
 return None
class State:
 def __init__(self,owner,tick,mode,lam):
  assert len(owner)==64 and type(tick) is int and mode in ('uniform','persist','global','gap','gap_spike','gap_own','gap_rank','phase')
  self.owner=owner;self.tick=tick;self.mode=mode;self.lam=lam;self.base=None;self.hist={};self.chain=digest([owner,tick,mode,pair(lam)]);self.updates=0
 def decay(self,h):
  if h is None:return F(0),F(0)
  t,p,n=h;assert t<self.tick;q=self.lam**(self.tick-t);return p*q,n*q
 def predict(self,pre,prior):
  fs=features(pre,prior,self.tick);x,y=self.decay(self.base);global_p=(x+1)/(x+y+2);rows=[]
  for f in fs:
   ctx=context(self.mode,f)
   if self.mode=='uniform':p=F(1,2)
   elif self.mode=='persist':p=F(3,4) if f['prior_own'] else F(1,4)
   elif self.mode=='global':p=global_p
   else:
    a,b=self.decay(self.hist.get(ctx));p=(a+2*global_p)/(a+b+2)
   rows.append(dict(zone=f['zone'],context=ctx,feature=f,units=units(p)))
  o=dict(owner=self.owner,tick=self.tick,mode=self.mode,retention=pair(self.lam),chain=self.chain,rows=rows,physical_authority=False)
  return dict(o,sha=digest(o))
 def observe(self,owner,f,pre,prior,pred,*,kind):
  if kind!='committed_stock' or owner!=self.owner or f['tick']!=self.tick or pred!=self.predict(pre,prior) or f['active']!=pre['route']:raise ValueError('exact current pre-route prediction before actual stock label')
  ev=events(f,self.tick,4,2);labels=[int(ev[r['zone']]) for r in pred['rows']]
  def add(h,yes,no):
   a,b=self.decay(h);return self.tick,a+yes,b+no
  self.base=add(self.base,sum(labels),len(labels)-sum(labels));counts={}
  for r,y in zip(pred['rows'],labels,strict=True):
   if r['context'] is not None:
    a,b=counts.get(r['context'],(0,0));counts[r['context']]=(a+y,b+1-y)
  for k,(a,b) in counts.items():self.hist[k]=add(self.hist.get(k),a,b)
  self.chain=digest([self.chain,pred['sha'],digest(f),labels]);self.tick+=1;self.updates+=len(labels);return labels
def evaluate(owner,warm,groups,mode,lam):
 prior=warm[-1];s=State(owner,prior['tick']+1,mode,lam);ll=[];br=[];correct=0;cal=[];tr=[]
 for g in groups:
  f=g['stock']['frame'];pre=g['pre_route'];p=s.predict(pre,prior)
  ys=s.observe(owner,f,pre,prior,p,kind='committed_stock')
  for row,y in zip(p['rows'],ys,strict=True):
   v=row['units']/Q;ll.append(-math.log(v if y else 1-v));br.append((v-y)**2);correct+=int((v>=.5)==bool(y));cal.append(abs(v-y))
  tr.append([p['sha'],ys]);prior=f
 assert s.updates==2*len(groups)
 return dict(observed=len(ll),nll=sum(ll)/len(ll),brier=sum(br)/len(br),accuracy_correct=correct,mae=sum(cal)/len(cal),trace_sha=digest(tr),final_chain=s.chain,physical_authority=False)
