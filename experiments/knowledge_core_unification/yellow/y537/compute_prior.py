"""Detached pre-only compute-prior, never physical authorization."""
from dataclasses import dataclass,asdict
import math
import numpy as np
from scipy.special import expit
from experiments.knowledge_core_unification.yellow.y483.adapter import pre_features
from experiments.knowledge_core_unification.yellow.y485.online import digest
from experiments.knowledge_core_unification.yellow.y491.domain_model import _fit_logistic
FIT=(28271,28273);CAL=(28277,28279);HELD=(28281,28283)
THRESHOLDS=(.25,.4,.55,.7,.85);ETAS=(.125,.25,.5)
FALLBACK=3
def req(v,m):
 if not v:raise ValueError(m)
def feature(pre,geom,mode):
 req(mode in ('history','phys') and len(geom)==2,'fixed feature mode and pending geometry')
 a=[]
 for z in range(2):
  p=pre_features(pre,z);h=np.asarray(pre['history'],dtype='f8')[:,z]
  a.extend([h[-1],h[-2:].mean(),h[-4:].mean(),h.mean()])
  if mode=='phys':
   raw=pre['phys'][z];s=raw['pyr'];d=raw['dendrite'];g=geom[z]
   req(set(g)=={'pending','mass','count','remaining','cursor','qmax'} and type(g['pending']) is bool,'declared pre-known pending geometry')
   a.extend([*pre['chem'][z],p['threshold'],raw['refr_eligible'],s['v_s'][0],s['v_s'][1],s['v_d'][0],s['ca'][0],d['branch_v'][0],d['branch_v'][3],d['plateau'][7],float(g['pending']),g['mass'],g['count'],g['remaining'],g['cursor'],g['qmax']])
 if mode=='phys':a.extend([pre['mesh'][0],pre['mesh'][1],pre['mesh'][3],pre['mesh'][7]])
 v=np.asarray(a,dtype='f8');req(np.isfinite(v).all(),'finite pre-only feature');return v
@dataclass(frozen=True)
class Model:
 mode:str;mu:tuple;scale:tuple;weights:tuple;threshold:float;eta:float
 def score(self,pre,geom,bias=0.):
  f=feature(pre,geom,self.mode);m=np.asarray(self.mu);s=np.asarray(self.scale);w=np.asarray(self.weights);req(f.shape==m.shape==s.shape and w.shape==(len(f)+1,) and np.all(s>0),'fixed model geometry')
  v=float(w[0]+np.dot((f-m)/s,w[1:])+bias);return float(expit(v))
def begin():return dict(bias=0.,skipped=0,observed=0,index=0)
def predict(model,state,pre,geom,eligible,mode):
 req(type(eligible) is bool and mode in ('always','periodic','history','frozen','adaptive'),'pre gate and mode')
 prob=model.score(pre,geom,state['bias'] if mode=='adaptive' else 0.) if model is not None else None
 forced=state['index']==0 or state['skipped']>=FALLBACK
 attempt=bool(eligible and (mode=='always' or forced or (mode not in ('periodic','always') and prob>=model.threshold)))
 return dict(mode=mode,score=prob,attempt=attempt,forced=bool(eligible and forced),eligible=eligible,prior_state=digest(state),physical_authority=False)
def observe(model,state,decision,label):
 req(decision['prior_state']==digest(state) and decision['physical_authority'] is False,'current compute decision pin')
 req(label is None or type(label) is bool and decision['attempt'],'actual preview only label, never skipped')
 req(not decision['attempt'] or type(label) is bool,'eligible preview must return actual label')
 out=dict(state);out['index']+=1
 if decision['attempt']:
  out['observed']+=1;out['skipped']=0
  if decision['mode']=='adaptive':out['bias']=float(np.clip(state['bias']+model.eta*(float(label)-decision['score']),-2.,2.))
 elif decision['eligible']:out['skipped']+=1
 return out,dict(before=digest(state),after=digest(out),label=label,bias_before=state['bias'],bias_after=out['bias'],updated=out['bias']!=state['bias'])
def fit_models(panels):
 req(len(panels)==2 and len({p['owner'] for p in panels})==2 and all(p['owner'] in FIT for p in panels),'exact owner-disjoint FIT cohort')
 req(all(any(type(r['label']) is bool for r in p['rows']) for p in panels),'each FIT owner has actual preview labels')
 rows=[r for p in panels for r in p['rows'] if type(r['label']) is bool];y=np.asarray([r['label'] for r in rows],dtype='f8');req(len(set(y))==2,'actual candidate classes')
 weights=np.concatenate([np.full(sum(type(r['label']) is bool for r in p['rows']),len(rows)/(len(panels)*sum(type(r['label']) is bool for r in p['rows']))) for p in panels])
 result={}
 for mode in ('history','phys'):
  X=np.stack([feature(r['pre'],r['geom'],mode) for r in rows]);mu,sd,w=_fit_logistic(X,y,weights,4.);result[mode]=Model(mode,tuple(mu),tuple(sd),tuple(w),.5,0.)
 return result
def replay(model,episodes,mode):
 totals=dict(eligible=0,preview=0,positive=0,observed_positive=0,observed_negative=0,changes=0,windows=0,windows_retained=0,first_delays=[],max_skipped=0)
 for e in episodes:
  st=begin();actual=[];observed=[]
  for i,r in enumerate(e['rows']):
   eligible=type(r['label']) is bool;d=predict(model,st,r['pre'],r['geom'],eligible,mode);y=r['label'] if d['attempt'] else None
   if eligible:totals['eligible']+=1
   if r['label'] is True:totals['positive']+=1;actual.append(i)
   if d['attempt']:totals['preview']+=1;totals['observed_positive']+=y is True;totals['observed_negative']+=y is False
   if y is True:observed.append(i)
   st,receipt=observe(model,st,d,y);totals['changes']+=receipt['updated'];totals['max_skipped']=max(totals['max_skipped'],st['skipped'])
  # Fixed disjoint 8-slot windows; no label imputation where no opportunity.
  for start in range(0,len(e['rows']),8):
   if any(start<=v<start+8 for v in actual):
    totals['windows']+=1;totals['windows_retained']+=any(start<=v<start+8 for v in observed)
  if actual:totals['first_delays'].append((observed[0]-actual[0]) if observed else len(e['rows']))
 return totals
def select(models,cal):
 req(cal and all(p['owner'] in CAL for p in cal) and len({p['owner'] for p in cal})==len(cal),'owner-disjoint CAL')
 candidates={}
 for mode,mkey in [('history','history'),('frozen','phys'),('adaptive','phys')]:
  good=[];allrows=[]
  for t in THRESHOLDS:
   for eta in ETAS if mode=='adaptive' else (0.,):
    m=Model(**dict(asdict(models[mkey]),threshold=t,eta=eta));rows=[replay(m,p['episodes'],mode) for p in cal]
    # Require all observed opportunity-bearing 8-slot windows retain one,
    # first opportunity delay <=3 slots, no starvation; never strict physical
    # zero-FP rule. Compute saving first, positive recall as tiebreaker.
    ok=all(r['windows']>0 and r['windows']==r['windows_retained'] and all(z<=3 for z in r['first_delays']) and r['max_skipped']<=FALLBACK for r in rows)
    ent=dict(model=asdict(m),cal=rows,admitted=ok);allrows.append(ent)
    if ok:good.append((sum(r['preview'] for r in rows),-sum(r['observed_positive'] for r in rows),t,eta,ent))
  candidates[mode]=dict(grid=allrows,selected=min(good,key=lambda r:r[:4])[-1] if good else None)
 return candidates
