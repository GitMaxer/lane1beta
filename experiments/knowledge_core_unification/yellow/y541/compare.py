"""Independent exact stock-only reproduction audit, without cross-run wall
clock metadata equality. Full raw current/rollback records are local."""
import json,sys,hashlib
from pathlib import Path
from experiments.knowledge_core_unification.yellow.y485.online import digest
def audit(old,new):
 a=json.loads(old.read_bytes());b=json.loads(new.read_bytes())
 assert a['seed']==b['seed'] and a['status']==b['status']
 def fit(x):return {k:dict({kk:vv for kk,vv in v.items() if kk!='owner_sha'},report={kk:vv for kk,vv in v['report'].items() if kk!='seconds'}) for k,v in x.items()}
 assert digest(fit(a['fit']))==digest(fit(b['fit']))
 out=dict(seed=b['seed'],status=b['status'],old_archive_sha=hashlib.sha256(old.read_bytes()).hexdigest(),new_archive_sha=hashlib.sha256(new.read_bytes()).hexdigest(),committed=b['physical_ticks'],speculative=b['preview_ticks'],arms=[])
 if b['status']!='complete':
  assert a['physical_ticks']==b['physical_ticks'];return out
 for k in ('D_clock','D_rng_sha','D_projector_sha','frozen_weight_sha','chart_sha'):assert a[k]==b[k]
 for x,y in zip(a['attempts'],b['attempts'],strict=True):
  for k in ('source','source_name','field_sha','source_pin','plans'):assert x[k]==y[k]
  for mode,v in y['arms'].items():
   u=x['arms'][mode]
   for k in ('start','status','terminal','physical_ticks','route_ticks','preview_ticks','spent','tonic_spent_units','cursor','chain','final_clocks','h_unchanged','field'):assert v[k]==u[k],(mode,k)
   assert u['baseline']==x['arms']['always_stock']['baseline'] and v['baseline']==y['arms']['always_stock']['baseline']
   avoided=0;actual=spec=0
   for r,s in zip(u['records'],v['records'],strict=True):
    for k in ('pre','pre_rng','snapshot_sha','lazy','selected','receipt','branch_rows','local_rows','measured_branch','local_admission','tonic_spent_units','fatal'):assert digest(r[k])==digest(s[k]),(mode,k)
    actual+=1
    avoided+=sum(w is not None and w.get('plan') is not None for w in s['local_rows'])
    for c,d in zip(r['candidates'],s['candidates'],strict=True):
     assert digest({k:v for k,v in c.items() if k!='restored'})==digest({k:v for k,v in d.items() if k!='restored'}),(mode,c['subset'])
     assert c['restored']['sha']==r['pre_sha'] and d['restored']['sha']==s['pre_sha']
     assert {k:v for k,v in c['restored'].items() if k!='sha'}=={k:v for k,v in d['restored'].items() if k!='sha'}
     spec+=1;avoided+=sum(w is not None and w.get('plan') is not None for w in d['raw']['local_rows'])
   assert actual==v['route_ticks'] and spec==v['preview_ticks']
   out['arms'].append(dict(source=y['source'],mode=mode,actual=actual,speculative=spec,avoided_confirmed_local_clone_calls=avoided,field=v['field']['status'],old_operations=sum(r['preview_seconds']+r['actual_seconds'] for r in u['records']),new_operations=sum(r['preview_seconds']+r['actual_seconds'] for r in v['records']),new_arm_wall=v['wall_seconds'],old_arm_wall=u['wall_seconds']))
 return out
if __name__=='__main__':
 old,new=[Path(x) for x in sys.argv[1:]]
 print(json.dumps(audit(old,new),indent=2))
