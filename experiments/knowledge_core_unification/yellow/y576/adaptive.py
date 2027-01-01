"""Owner-local bounded causal prequential transport-share residual."""
from dataclasses import dataclass,asdict
from fractions import Fraction as F
import math
from experiments.knowledge_core_unification.yellow.y571.calibrate import label,predictions,distribute,body,stamp,need,Q
from experiments.knowledge_core_unification.yellow.y485.online import digest
ETAS=(.05,.15,.30,.60);LAMBDAS=(1.,.98,.90);BOUND=.5
MODES=('genuine','lag','shuffle','no_update')
def clip(v):return max(-BOUND,min(BOUND,v))
@dataclass(frozen=True)
class Config:
 eta:float;retention:float;mode:str='genuine'
 def validate(self):
  need(self.mode in MODES and self.retention in LAMBDAS and (self.eta in ETAS if self.mode!='no_update' else self.eta==0.),'fixed preregistered adaptive grid/control')
 @property
 def identity(self):return digest(asdict(self))
@dataclass(frozen=True)
class PairState:
 edges:tuple;structural_pins:tuple;delta:float;last:int
 def effective(self,t):
  need(t>self.last and math.isfinite(self.delta) and abs(self.delta)<=BOUND,'strictly prior bounded learned state')
  return self.delta # retention applied by controller to elapsed gap

def pair_key(pre):
 ids=tuple(tuple(r['edge']) for r in pre['edges']);pins=tuple(r['structural_sha'] for r in pre['edges'])
 need(len(ids)==2 and len(set(ids))==2 and all(e[1]==pre['target'] for e in ids),'actual same-receiver ordered pair')
 return ids,pins
class Controller:
 """No label in propose(); apply only audited actual observations after
 both target predictions are sealed for this native tick."""
 def __init__(self,owner,config):
  config.validate();self.owner=owner;self.config=config;self.state={};self.history=[];self.last_tick=None
 @property
 def learned_sha(self):return digest([self.owner,self.config.identity,[(z,asdict(s)) for z,s in sorted(self.state.items())]])
 @property
 def history_sha(self):return digest(self.history)
 def _effective(self,pre):
  st=self.state.get(pre['target']);ids,pins=pair_key(pre)
  if st is None:return 0.
  need(st.edges==ids and st.structural_pins==pins,'frozen actual structural edge identity')
  return st.effective(pre['tick'])*self.config.retention**max(0,pre['tick']-st.last-1)
 def propose(self,pre_rows):
  need(len(pre_rows)==2,'complete actual current native top2 pre rows')
  for p in pre_rows:
   body(p);need(p['owner']==self.owner and p['kind']=='stock_before_connector_output' and p['physical_authority'] is False and p['score_tick']==p['tick']-1,'same actual owner pre-only input')
  t=pre_rows[0]['tick'];root=pre_rows[0]['root']
  need(all(p['tick']==t and p['root']==root for p in pre_rows) and len({p['target'] for p in pre_rows})==2 and (self.last_tick is None or t==self.last_tick+1),'actual contiguous tick, both targets declared before labels')
  out=[]
  for p in pre_rows:
   d=self._effective(p);ids,_=pair_key(p);l=[r['logit_frob'] for r in p['edges']]
   probs=distribute([l[0]+d/2,l[1]-d/2],ids,1.) if all(v is not None for v in l) else predictions(p,1.,'frob')
   out.append(dict(target=p['target'],pre_sha=p['sha'],scope_pin=p['scope_pin'],p=probs,effective_delta=d))
  return stamp(dict(owner=self.owner,tick=t,root=root,config=self.config.identity,before_learned_sha=self.learned_sha,before_history_sha=self.history_sha,predictions=out,physical_authority=False))
 def advance(self,receipt,pre_rows,observations):
  """After-tick only. Validate all actual labels before mutating any pair.
  Causal controls sample exclusively prior history, never current/future."""
  body(receipt);need(digest(receipt)==digest(self.propose(pre_rows)) and len(observations)==2,'exact sealed before-current prediction and complete after-label group')
  checked=[]
  for p,o,r in zip(pre_rows,observations,receipt['predictions'],strict=True):
   ids,m=label(p,o);need(o['kind']=='observed_stock_signed_l1' and o['causal_effect'] is False and p['target']==r['target'],'actual audited stock label only')
   both=all(v>0 for v in m);res=None
   if both:
    l=[q['logit_frob'] for q in p['edges']];need(all(v is not None for v in l),'two actual positives require full prior support')
    res=clip(math.log(float(m[0]/m[1]))-(l[0]-l[1]))
   checked.append((p,o,r,both,res))
  old_history=tuple(self.history);updates=[];additions=[]
  for p,o,r,both,res in checked:
   z=p['target'];status='no_both_positive';chosen=None
   if both:
    additions.append(dict(target=z,tick=p['tick'],residual=res,label_sha=o['sha']))
    if self.config.mode=='genuine':chosen=res
    elif self.config.mode=='lag':
     prior=[x for x in old_history if x['target']==z];chosen=prior[-1]['residual'] if prior else None
    elif self.config.mode=='shuffle' and old_history:
     # Deterministic prior-history label permutation; no current target
     # residual included. Same eligibility, but initial control may defer.
     j=int(digest([self.owner,p['tick'],z,self.config.identity])[:16],16)%len(old_history);chosen=old_history[j]['residual']
    if self.config.mode=='no_update':status='no_update_control'
    elif chosen is None:status='prior_control_unavailable'
    else:
     d=r['effective_delta'];v=clip((1-self.config.eta)*d+self.config.eta*chosen);ids,pins=pair_key(p);old=self.state.get(z);self.state[z]=PairState(ids,pins,v,p['tick'])
     status='updated';change=(v!=(old.delta if old is not None else 0.));updates.append(dict(target=z,status=status,changed_value=change,label_sha=o['sha']));continue
   updates.append(dict(target=z,status=status,changed_value=False,label_sha=o['sha']))
  # No current label available to any same-tick proposal or sham selection.
  self.history.extend(additions);self.last_tick=receipt['tick']
  if not any(u['status']=='updated' for u in updates):need(self.learned_sha==receipt['before_learned_sha'],'no learned write without admitted current update')
  return stamp(dict(owner=self.owner,tick=self.last_tick,proposal_sha=receipt['sha'],after_learned_sha=self.learned_sha,after_history_sha=self.history_sha,updates=updates,physical_authority=False))

def owner_eval(rows,config):
 need(rows and all(p['owner']==rows[0][0]['owner'] for p,o in rows),'one actual owner trajectory only')
 c=Controller(rows[0][0]['owner'],config);trace=[];errors=[];baseline={k:[] for k in ('frob','count','uniform')};nzero=nsingle=ndouble=updates=changed=deferred=0;sup=dict(tp=0,tn=0,fp=0,fn=0);last=None;bind={}
 def losses(m,probs):
  need(all(v>0 for v in probs),'positive observed label, refused missing support')
  y=[float(v/sum(m)) for v in m];q=[v/Q for v in probs];nll=-math.fsum(a*math.log(b) for a,b in zip(y,q));h=-math.fsum(a*math.log(a) for a in y);mae=math.fsum(abs(a-b) for a,b in zip(y,q))/2
  return (nll,nll-h,mae)
 need(len(rows)%2==0,'complete current native receiver pairs')
 for i in range(0,len(rows),2):
  ps=[p for p,o in rows[i:i+2]];os=[o for p,o in rows[i:i+2]]
  for p in ps:
   ids,pins=pair_key(p);z=p['target'];need(z not in bind or bind[z]==(ids,pins),'no hidden edge structural remap within owner');bind[z]=(ids,pins)
  # Strict separation: no current observation read before propose.
  proposal=c.propose(ps)
  for p,o,r in zip(ps,os,proposal['predictions'],strict=True):
   ids,m=label(p,o);n=sum(v>0 for v in m);nzero+=n==0;nsingle+=n==1;ndouble+=n==2
   for pr,ac in zip(r['p'],m):
    a=pr>0;b=ac>0;sup['tp' if a and b else 'fp' if a else 'fn' if b else 'tn']+=1
   if n==2:
    errors.append(losses(m,r['p']))
    for k in baseline:baseline[k].append(losses(m,predictions(p,1.,k)))
  after=c.advance(proposal,ps,os)
  updates+=sum(u['status']=='updated' for u in after['updates']);changed+=sum(u['changed_value'] for u in after['updates']);deferred+=sum(u['status']=='prior_control_unavailable' for u in after['updates'])
  trace.append((proposal['sha'],after['sha']))
 def avg(x):return dict(zip(('nll','kl','share_mae'),(math.fsum(r[j] for r in x)/len(x) if x else None for j in range(3))))
 return dict(owner=c.owner,config=asdict(config),groups=len(rows),all_zero=nzero,single=nsingle,double=ndouble,updates=updates,changed_values=changed,sham_deferred=deferred,support=sup,metric=avg(errors),baseline={k:avg(v) for k,v in baseline.items()},learned_sha=c.learned_sha,history_sha=c.history_sha,trace_sha=digest(trace),physical_authority=False)
def evaluate(owners,config):
 need(owners and len(set(owners))==len(owners),'explicit owner cohort')
 results=[owner_eval(rows,config) for o,rows in sorted(owners.items())]
 need(all(r['owner']==o for r,o in zip(results,sorted(owners))),'actual owner binding')
 def mean(vals):
  v=[r for r in vals if r['nll'] is not None]
  return {k:math.fsum(r[k] for r in v)/len(v) if v else None for k in ('nll','kl','share_mae')}
 return dict(config=asdict(config),owners=results,owner_balanced=mean([r['metric'] for r in results]),baseline={k:mean([r['baseline'][k] for r in results]) for k in ('frob','count','uniform')},groups=sum(r['groups'] for r in results),all_zero=sum(r['all_zero'] for r in results),single=sum(r['single'] for r in results),double=sum(r['double'] for r in results),updates=sum(r['updates'] for r in results),changed_values=sum(r['changed_values'] for r in results),sham_deferred=sum(r['sham_deferred'] for r in results),support={k:sum(r['support'][k] for r in results) for k in ('tp','tn','fp','fn')},physical_authority=False)
def seal_cal(owners):
 grid=[]
 for eta in ETAS:
  for lam in LAMBDAS:
   r=evaluate(owners,Config(eta,lam));grid.append(dict(config=r['config'],owner_balanced=r['owner_balanced'],owners=[dict(owner=o['owner'],metric=o['metric'],double=o['double']) for o in r['owners']],updates=r['updates'],changed_values=r['changed_values'],trace_sha=digest([o['trace_sha'] for o in r['owners']])))
 need(all(g['owner_balanced']['nll'] is not None for g in grid),'actual CAL two-positive observations')
 best=min(grid,key=lambda r:(r['owner_balanced']['nll'],r['config']['eta'],-r['config']['retention']))
 return stamp(dict(kind='Y576_CAL_only',owners=sorted(owners),original_rows_sha={str(o):digest(rows) for o,rows in sorted(owners.items())},grid=grid,config=best['config'],physical_authority=False))
def controls(owners,seal):
 body(seal);cfg=Config(**seal['config']);out={}
 for mode in MODES:
  x=Config(0. if mode=='no_update' else cfg.eta,cfg.retention,mode);out[mode]=evaluate(owners,x)
  if mode=='no_update':
   need(out[mode]['owner_balanced']==out[mode]['baseline']['frob'] and out[mode]['updates']==out[mode]['changed_values']==0,'exact frozen no-update')
 return out
