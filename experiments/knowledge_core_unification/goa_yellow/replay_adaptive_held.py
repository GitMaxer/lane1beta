"""Re-execute only frozen FIT rule on all held actual cases."""
import argparse,json
from pathlib import Path
from dataclasses import asdict
from .benchmark_adaptive_graph_batch import *
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--held',required=True);p.add_argument('--rule',required=True);p.add_argument('--out',required=True);a=p.parse_args()
 h,classify,Q,B,extract,verify=load_actual();binding=bind_hkb_read(h.read);rule=ExplicitRule(**json.loads(Path(a.rule).read_text()));data=json.loads(Path(a.held).read_text());cache={};out=[]
 for y in data:
  k=(y['seed'],y['n'],y['family'])
  if k not in cache:
   w,v,eb=fixture(h,Q,B,extract,y['n'],y['family'],y['seed']);q=Q('owner',w.version,'C',v.roles,1,subjects=tuple(s.subject for s in v.seeds),expected_scope_version=w.scope_versions['C'])
   p=classify(w,scope='C',version=w.version,scope_version=w.scope_versions['C'],keys=tuple(e.id for e in v.edges),budget=y['n']+y['n']*(y['n']-1)//2)
   g=CompatibilityGraph.from_edges(p.ids,p.compatible,p.forbidden);cache[k]=(w,q,eb,g)
  w,q,eb,g=cache[k];t=GraphBatchTask(q,OBJECTIVES,50,M,'direct_cover');z=run_feature_arm(binding,w,t,extraction_budget=eb,total_budget=y['cap'],rule=rule)
  r=pack(z.batch,g,y['truth'],y['k3']);assert (asdict(z.features)if z.features else None)==y['features'] and z.feature_work==y['fee'] and r==select(y,rule)
  out.append(dict(seed=y['seed'],n=y['n'],family=y['family'],cap=y['cap'],chosen=z.chosen,reason=z.reason,fee=z.feature_work,result=r))
 Path(a.out).write_text(json.dumps(out,sort_keys=True,separators=(',',':')));print(len(out))
