"""Retrospective presealed K1/K2 proposal/coverage replay only on audited Y611.
No alternate actual native result fabricated, no new model updates or ticks.
"""
import json,sys,hashlib,collections
from pathlib import Path
import numpy as np
from experiments.knowledge_core_unification.yellow.y485.online import digest
from experiments.knowledge_core_unification.yellow.y611.audit import audit as audit611
from experiments.knowledge_core_unification.yellow.y604.archive import calibrate
from experiments.knowledge_core_unification.yellow.y622.markov import seal_shortlist,verify_shortlist

def audit(p,cal,rl,el,calibrated):
 check=audit611(p,cal,rl,el,calibrated);x=json.loads(p.read_bytes());assert check['status']=='complete_paired_attempt' and check['full_route_pair_exact']
 out=dict(seed=x['seed'],prior_raw_sha=check['raw_sha'],arms={})
 for mode,a in x['arms'].items():
  c=collections.Counter();
  for r in a['records']:
   old=r['nomination'];pr=dict(zip(('route','markov','event_mask','event_marginal'),(np.asarray(z) for z in old['prediction_material']),strict=True));p0=r['panel'];cur=r['current'];n1=seal_shortlist(p0,cur,old['model_before_sha'],pr,1);n2=seal_shortlist(p0,cur,old['model_before_sha'],pr,2);assert verify_shortlist(n1,p0,cur,old['model_before_sha'],pr,1) and verify_shortlist(n2,p0,cur,old['model_before_sha'],pr,2) and n1['ordered']==n2['ordered'];c['rows']+=1
   route=tuple(r['route']);ev=r['stock_shadow_event'];children=n2['ordered'];c['none']+=int(not children)
   if not children:continue
   z=children[0]['selected']['zone'];c['nominal_primary']+=1;c['primary_route_covered']+=int(z in route);c['primary_stock_event_hit']+=int(ev[z]);c['pair_route_covered']+=int(any(y['selected']['zone'] in route for y in children));c['pair_stock_event_hit']+=int(any(ev[y['selected']['zone']] for y in children));c['alternate_route_after_primary_inactive']+=int(len(children)==2 and z not in route and children[1]['selected']['zone'] in route)
   # Existing Y611 actual selection may coincide. Never infer outcomes for
   # unexecuted alternatives or reuse actual old policy proof as new authority.
   actual=r['actual']['receipt']['decision']['subset'];c['existing_actual_primary_match']+=int(tuple(actual)==(z,));c['existing_actual_alternate_match']+=int(len(children)==2 and tuple(actual)==(children[1]['selected']['zone'],))
  out['arms'][mode]=dict(c)
 return out
if __name__=='__main__':
 d,cal,rl,el=map(Path,sys.argv[1:]);c=calibrate(cal,json.loads(rl.read_text()));rows=[audit(d/f'{s}.json',cal,rl,el,c) for s in (28671,28673,28677)];total=collections.Counter()
 for r in rows:
  for a in r['arms'].values():total.update(a)
 print(json.dumps(dict(scope='detached prior archived Y611 actual current root and nominal/stock-shadow coverage only; no alternate physical efficacy or extra native authority',actual_added_native_ticks=0,owners=rows,total=dict(total)),indent=2))
