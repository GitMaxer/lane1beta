"""Actual common core entry-point stale-dependency counterexample and correction."""
import argparse,json,time,resource
from pathlib import Path
import numpy as np
from scoped_chart_bridge import ScopedChartBridge,affected
from chart_bridge import ChartBridge,Measurement,Measurements
from knowledge_core import KnowledgeCore
from experiment_core import row,c
from benchmark import world,N,NEW,C,K
SEEDS=((18101,'shared'),(18107,'mixed'),(18121,'arbitrary'))
def run(seed,kind):
 rng=np.random.default_rng(seed);parent,splits=world(seed,kind);core=KnowledgeCore(max_events=100_000);m=Measurements();scopes={f'ctx-{j}':j for j in range(C)};cats={f'category-{i}':i for i in range(N+NEW)};partners={f'partner-{j}':j for j in range(K)};raw=[];records=[];mutations=[]
 def add_measurement(r):
  m.add(r);records.append(r.__dict__);mutations.append(dict(action='add',event=r.event_id))
 def revoke_measurement(event):
  m.revoke(event);mutations.append(dict(action='revoke',event=event))
 for identity in list(cats)+list(partners)+[f'subject-{i}'for i in range(N+NEW)]:core.add_anchor(identity,rng.normal(size=64))
 def add(stage,subset=None):
  for l,(xs,ys)in enumerate(splits[stage][:3]):
   name=('fit','val','cal')[l]
   for x,y in zip(xs,ys):
    i,j,b=map(int,x)
    if subset is not None and i!=subset:continue
    for w in range(2):
     e=f'{seed}:{i}:{j}:{b}:{name}:{w}';r=Measurement(i,j,b,float(y),e,e+':group',name);add_measurement(r)
 add('old');old=ChartBridge(core,scopes,cats,partners,m,parent,seed);new=ScopedChartBridge(core,scopes,cats,partners,m,parent,seed);old.fit(N,C,K);new.fit(N,C,K);assert old.state.base_digest()==new.state.base_digest();base=new.state.base_digest();queries={}
 for stage in ('old','new'):
  x,y=splits[stage][3];seen=set()
  for i,j,b in map(tuple,x.tolist()):
   if (i,j)in seen:continue
   seen.add((i,j));scope=f'ctx-{j}';o=f'{i}-{j}-{b}';agent=f'subject-{i}';partner=f'partner-{b}';cat=f'category-{i}';row(core,scope,o,(agent,partner,cat),raw);q=(c(core,scope,'agent',agent,o),c(core,scope,'attribute',partner,o));queries[i,j]=(scope,q,'object',partner)
 def predict(bridge,i,j):return bridge.predict(*queries[i,j])
 before={k:predict(new,*k)for k in queries};assert all(before[k]['status']=='UNKNOWN'for k in queries if k[0]>=N);old_after_base={k:predict(old,*k)for k in queries if k[0]<N};assert all(before[k]==v for k,v in old_after_base.items());counter={}
 accepted=[k for k in old_after_base if old_after_base[k]['status']=='CONDITIONAL_PREDICTION']
 if accepted:
  i,j=accepted[0];key=next(k for k,rs in m.rows.items()if k[:2]==(i,j)and rs[0].stage=='fit');r=m.rows[key][0];bad=Measurement(*key,r.value+.3,f'{seed}:conflict',f'{seed}:conflict-group','fit');add_measurement(bad)
  try:m.dataset(set(range(N)))
  except ValueError:counter['dataset_refuses_conflict']=True
  else:raise AssertionError('conflict fixture not exercised')
  a=predict(old,i,j);b=predict(new,i,j);assert a['status']=='CONDITIONAL_PREDICTION'and b['status']=='UNKNOWN'and b['reason']=='stale_chart_evidence';counter.update(old_stale_admitted=True,new_stale_refused=True)
  revoke_measurement(bad.event_id);assert predict(new,i,j)==before[i,j];counter['exact_original_membership_restored']=True
  vg=next(rs[0].group for rs in m.rows.values()if rs and rs[0].stage=='val');bad2=Measurement(*key,r.value,f'{seed}:leak',vg,'fit');add_measurement(bad2);assert predict(old,i,j)['status']=='CONDITIONAL_PREDICTION'and predict(new,i,j)['status']=='UNKNOWN';counter['group_leak_refused']=True;revoke_measurement(bad2.event_id);assert predict(new,i,j)==before[i,j]
 for cat in range(N,N+NEW):add('new',cat);new.extend(cat)
 after={k:predict(new,*k)for k in queries};assert all(after[k]==before[k]for k in queries if k[0]<N);assert new.state.base_digest()==base
 revision=[];corrected_modes=set()
 for mode in ('local','shared'):
  # Fixed first actually admitted scope of the selected model type; no target values or test metric used.
  options=[(e.category,j)for e in new.state.extensions for j,m0 in enumerate(e.choices)if m0==mode and after[e.category,j]['status']=='CONDITIONAL_PREDICTION'];options=[p for p in options if p[0] not in corrected_modes]
  if not options:continue
  i,j=options[0];corrected_modes.add(i);original=new.state;original_results={k:predict(new,*k)for k in queries};key=next(k for k,rs in m.rows.items()if k[:2]==(i,j)and rs[0].stage=='fit');prior_records=list(m.rows[key]);value=prior_records[0].value+.01
  for r in prior_records:revoke_measurement(r.event_id)
  for w in range(2):
   r=Measurement(*key,value,f'{seed}:revision:{mode}:{w}',f'{seed}:revision:{mode}:group:{w}','fit');add_measurement(r)
  current,_=new._capture({i});expected=affected(new._extensions[i],current[i],new.state.choices);dirty={(a,b)for a,b in queries if new.stale_for(a,b)};assert dirty=={(i,k)for k in expected}
  stale_results={k:predict(new,*k)for k in queries};assert all(stale_results[k]['status']=='UNKNOWN'for k in dirty);assert all(stale_results[k]==original_results[k]for k in queries if k not in dirty)
  st=new.revise_extension(i);final={k:predict(new,*k)for k in queries};assert all(final[k]==original_results[k]for k in queries if k not in dirty);assert st.base_digest()==base;assert all(a is b for z,(a,b)in enumerate(zip(original.extensions,st.extensions))if z!=i-N);assert not any(new.stale_for(*k)for k in queries)
  # Independent augmented least-squares oracle, not the implementation normal-equation solve.
  xs,_=m.dataset({i});f,yf=xs[:2];factor=st.shared if mode=='shared'else st.local[j];sel=np.isin(f[:,1],[q for q,z in enumerate(st.choices)if z=='shared'])if mode=='shared'else f[:,1]==j;slot=f[sel,1]*K+f[sel,2]if mode=='shared'else f[sel,2];A=factor.V[slot];prior=factor.U[np.asarray(st.parent)==int(parent[i])].mean(0);lam=np.sqrt(.1);oracle=np.linalg.lstsq(np.r_[A,lam*np.eye(A.shape[1])],np.r_[yf[sel]-factor.center[slot],lam*prior],rcond=None)[0];actual=st.extensions[i-N].shared if mode=='shared'else st.extensions[i-N].local[j];delta=float(np.max(np.abs(actual-oracle)));assert delta<1e-10
  revision.append(dict(oracle_max_delta=delta,coordinate=list(key),old_measurement_ids=[r.event_id for r in prior_records],new_value=value,mode=mode,category=i,context=j,dirty_contexts=sorted(expected),dirty_queries=len(dirty),unaffected_exact=len(queries)-len(dirty),changed_coordinate=True,affected_before=original_results[i,j],affected_after=final[i,j],old_extension_immutable=original.extensions[i-N] is not st.extensions[i-N]))
 return dict(seed=seed,kind=kind,base_modes=list(new.state.choices),old_query_count=N*C,new_query_count=NEW*C,new_before_unknown=sum(before[k]['status']=='UNKNOWN'for k in queries if k[0]>=N),new_after_admitted=sum(after[k]['status']=='CONDITIONAL_PREDICTION'for k in queries if k[0]>=N),old_exact=True,base_digest=base,counterexample=counter,revisions=revision,raw=dict(source_rows=raw,measurements=records,measurement_mutations=mutations,anchor_codes={i:v.tolist()for i,v in core.anchors.mapping().items()},cue_receipts=[[e,list(v)]for e,v in core._cue_receipts.items()],base_results=[(list(k),v)for k,v in before.items()],new_results=[(list(k),v)for k,v in after.items()]))
def main():
 p=argparse.ArgumentParser();p.add_argument('out',type=Path);a=p.parse_args();t=time.perf_counter();rows=[]
 for seed,kind in SEEDS:
  r=run(seed,kind);rows.append(r);print(seed,{k:v for k,v in r.items()if k!='raw'},flush=True)
 a.out.write_text(json.dumps(dict(rows=rows,runtime_seconds=time.perf_counter()-t,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),allow_nan=False,indent=2)+'\n')
if __name__=='__main__':main()
