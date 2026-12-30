"""Fresh actual core role-occurrence-to-RFC13 numerical atlas benchmark."""
import argparse,json,time,resource
from dataclasses import asdict
from pathlib import Path
import numpy as np
from occurrence_atlas import *
from semantic_atlas import RoleBinding
from knowledge_core import KnowledgeCore,Evidence
from experiment_core import row
SLOTS=(('agent','agent-0'),('patient','patient-0'),('patient','patient-1'),('attribute','attribute-0'),('context','context-0'),('recipient','recipient-0'));NAMES=tuple(f'slot-{i}'for i in range(len(SLOTS)));SCHEMA=OccurrenceSchema(SLOTS,.025);PAIRS=(0,5,8);COEF=(2.,-3.,1.5);SEEDS=((18203,'structured'),(18211,'structured'),(18217,'random'))
def run(seed,kind):
 rng=np.random.default_rng(seed);core=KnowledgeCore(roles=NAMES,max_events=200000);stages=('train',)*4+('selection',)*3+('calibration',)*3+('test',)*3;splits={k:[]for k in set(stages)};adapters=[];raw=[];records=[];repeat=0;direct_old_reject=0
 for w,stage in enumerate(stages):
  scope=f'{seed}:world:{w}';ids=[f'{scope}:a{i}'for i in range(72)];vs={i:rng.normal(size=64)for i in ids};alias=f'{scope}:alias';vs[alias]=vs[ids[0]].copy()
  for k,v in vs.items():core.add_anchor(k,v)
  store=AnchorStore(scope,{i:core.anchors.code(i)for i in vs});a=OccurrenceCoreAdapter(core,scope,store,SCHEMA,dict(zip(NAMES,SLOTS)));obs=[]
  for e in range(48):
   anchors=list(map(str,rng.choice(ids,size=len(SLOTS),replace=False)))
   if e%3==0:anchors[2]=anchors[1] # same-role multiple slots same anchor
   if e%5==0:anchors[5]=anchors[0] # different roles same anchor
   if e==46:anchors=[ids[0],*ids[1:6]]
   if e==47:anchors=[alias,*ids[1:6]]
   event=f'{scope}:e{e}';row(core,scope,event,tuple(anchors),raw);b,proof=a.binding(event);assert b is not None
   perm=tuple(Slot(*SLOTS[j],anchors[j])for j in rng.permutation(len(SLOTS)));assert SCHEMA.bind(event,scope,perm)==b
   if len(set(anchors))<len(anchors):
    repeat+=1
    try:RoleBinding(event,scope,SCHEMA.pair_schema.roles,tuple(anchors))
    except ValueError:direct_old_reject+=1
    else:raise AssertionError('stock one-to-one unexpectedly accepted')
   z=SCHEMA.pair_schema.encode(store,b);y=float(sum(z[j]*SCHEMA.step*v for j,v in zip(PAIRS,COEF))+rng.normal(0,.02))if kind=='structured'else float(rng.normal());o,_=a.observed_training(event,(y,));splits[stage].append(o);obs.append((b,y,z));records.append(dict(scope=scope,stage=stage,event=event,anchors=anchors,code=z,target=y,proof=proof))
  adapters.append((stage,a,obs))
 model=train_occurrence_atlas(SCHEMA,f'role-source:{seed}',splits['train'],splits['selection'],splits['calibration'],max_facets=6);pred=[];exact=0;dot=0;alias_checks=0;revocations=0;swap_changed=0;swaps=0;unknown_shapes=0;bounds=0
 # Naive role collapse loses second patient slot: explicit same evidence train ridge over remaining coordinates.
 omit=2;keep=[i for i,(a,b)in enumerate(SCHEMA.pair_schema.pairs)if omit not in (a,b)];x=np.array([o.numeric().code for o in splits['train']],float)[:,keep]*SCHEMA.step;y=np.array([o.future[0]for o in splits['train']]);xm=x.mean(0);w=np.linalg.solve((x-xm).T@(x-xm)+.01*np.eye(len(keep)),(x-xm).T@(y-y.mean()));ym=y.mean()
 for stage,a,obs in adapters:
  if stage!='test':continue
  ix=model.index(a.store);full={}
  for b,y,z in obs:ix.add(b);full.setdefault(z,set()).add(b.event)
  for b,y,z in obs:
   q=a.query(ix,b.event);assert q['complete']and set(q['matches'])==full[z]and not q['identity_asserted'];exact+=1;dot+=q['dots'];p=a.predict(model,b.event);sparse=float(model.fitted.model.predict(a.store,b)[0]);dense=float(model.fitted.full.predict(a.store,b)[0]);naive=float((np.array(z)[keep]*SCHEMA.step-xm)@w+ym);pred.append(dict(scope=a.scope,event=b.event,target=y,sparse=sparse,dense=dense,naive=naive,admitted=p['status']=='CONDITIONAL_PREDICTION',matches=q['matches']))
   if b.anchors[1]!=b.anchors[2]:
    v=list(b.anchors);v[1],v[2]=v[2],v[1];bb=SCHEMA.bind('swap',a.scope,tuple(Slot(*s,t)for s,t in zip(SLOTS,v)));swaps+=1;swap_changed+=int(SCHEMA.pair_schema.encode(a.store,bb)!=z)
  b=obs[46][0];q=a.query(ix,b.event);assert f'{a.scope}:e47'in q['matches']and b.anchors[0]!=obs[47][0].anchors[0];alias_checks+=1;qq=a.query(ix,b.event,max_candidates=1);assert qq['status']=='INCOMPLETE'and not qq['matches'];bounds+=1
  alt=OccurrenceSchema(SLOTS[:-1],SCHEMA.step);bb=alt.bind('shape',a.scope,tuple(Slot(*s,t)for s,t in zip(SLOTS[:-1],b.anchors[:-1])));assert model.predict(a.store,bb)['status']=='UNKNOWN';unknown_shapes+=1
  # Actual source retraction: historical index still contains row, fresh adapter filters it.
  r=core.witnesses.latest[a.scope,f'{a.scope}:e46','w0'];ev=Evidence(a.scope,'retract-e46',f'{a.scope}:e46','w0',r.group,r.rev,'retract');core.observe(ev);raw.append(asdict(ev));q=a.query(ix,f'{a.scope}:e47');assert f'{a.scope}:e46'not in q['matches']and f'{a.scope}:e47'in q['matches']and q['historical_stale_filtered']>=1;assert a.predict(model,f'{a.scope}:e46')['status']=='UNKNOWN';revocations+=1
 return dict(seed=seed,kind=kind,promoted=model.fitted.model.promoted,facets=list(model.fitted.model.facets),repeat_bindings=repeat,stock_rejected=direct_old_reject,n_test=len(pred),admitted=sum(x['admitted']for x in pred),MSE={k:float(np.mean([(r[k]-r['target'])**2 for r in pred]))for k in ('sparse','dense','naive')},exact_queries=exact,dots=dot,dense_dots=len(pred)*SCHEMA.pair_schema.count,alias_checks=alias_checks,revocations=revocations,swap_changed=swap_changed,swaps=swaps,unknown_shapes=unknown_shapes,budget_refused=bounds,raw=dict(records=records,predictions=pred,source_rows=raw,anchor_codes={i:v.tolist()for i,v in core.anchors.mapping().items()}))
def main():
 p=argparse.ArgumentParser();p.add_argument('out',type=Path);a=p.parse_args();t=time.perf_counter();z=[]
 for seed,kind in SEEDS:
  r=run(seed,kind);z.append(r);print(seed,{k:v for k,v in r.items()if k!='raw'},flush=True)
 a.out.write_text(json.dumps(dict(rows=z,runtime_seconds=time.perf_counter()-t,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),allow_nan=False,indent=2)+'\n')
if __name__=='__main__':main()
