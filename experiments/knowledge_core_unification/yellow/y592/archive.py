"""Detached exact no-choice opportunity audit on already qualified archive."""
import argparse,json,hashlib,collections
from pathlib import Path
from fractions import Fraction as F
from experiments.knowledge_core_unification.hkb.bound_world import world,HOME
from experiments.knowledge_core_unification.hkb.superposition import Memory
from experiments.knowledge_core_unification.yellow.y427.authority import QualifiedPacket
from experiments.knowledge_core_unification.yellow.y558.audit import tree,eq
from experiments.knowledge_core_unification.yellow.y558.run import safety
from experiments.knowledge_core_unification.yellow.y556.map import choose
from experiments.knowledge_core_unification.yellow.y557.plan import build,start,choices,transition,propose,pending
from experiments.knowledge_core_unification.yellow.y485.online import digest,unpack
from experiments.knowledge_core_unification.yellow.y560.audit import audit_arm
from experiments.knowledge_core_unification.yellow.y561.audit import joint_audit

def run(path):
 b=path.read_bytes();doc=json.loads(b);assert doc['status']=='complete';seed=doc['seed'];w=world(seed+20000,12);m=Memory.acquire(w.body,('sense',),width=512,seed=seed);a=doc['sources'][0];q=QualifiedPacket.issue(m,(*HOME,'sense','agent',a['source'],'patient'));tt=[tree(t) for t in doc['trees']];caps=tuple(doc['capacities']);out={}
 for label,v in a['arms'].items():
  base=label in ('unperturbed','frozen_map');ch=a['initial_chemistry'] if base else a['perturbed_chemistry'];g=choose(q.packet.h()>0,caps,safety(ch),active_cap=2);cs,p=build(q,m,g,tt);assert eq(a['base_plan' if base else 'remap_plan'],__import__('dataclasses').asdict(p));mode=v['mode']
  if label.startswith('joint'):joint_audit(doc,q,m,g,cs,p,mode,v)
  else:audit_arm(doc,q,m,g,cs,p,mode,v)
  s=start(p,v['start'][0]);c=collections.Counter();
  for r in v['records']:
   assert not pending(p,s)['terminal'];safe=safety(r['pre_chemistry']);assert list(safe)==r['safe'];spec=choices(p,s,safe);active=tuple(r['shadow']['raw']['receipt']['frame']['active']);feasible=[x for x in spec if set(x['subset'])<=set(active)];c['groups']+=1
   if not spec:c['no_choice_before_router']+=1;assert not feasible
   elif not feasible:c['no_choice_after_actual_router']+=1
   else:c['with_native_candidate']+=1
   if not feasible:
    assert r['selected'] is None and not r['candidates'] and r['receipt']['decision']['subset']==[] and not any(r['receipt']['qualified']) and not any(v is not None and any(unpack(v['realized']).ravel()) for v in r['receipt']['deliveries']) and r.get('actual_tonic_units',0)==0
    assert digest(r['receipt'])==digest(r['shadow']['raw']['receipt'])
   elif r['selected'] is None:c['with_candidates_all_refused']+=1
   else:c['with_selected_candidate']+=1
   rr=r['receipt'];s,rrr=transition(p,s,propose(p,s,safe,rr['decision']['subset'],mode),rr['deliveries'],rr['frame'],rr['readback']);assert eq(rr,rrr)
  out[label]=dict(c)
 return dict(seed=seed,raw_sha=hashlib.sha256(b).hexdigest(),arms=out)
if __name__=='__main__':
 o=[run(Path(p)) for p in __import__('sys').argv[1:]];total=collections.Counter();
 for x in o:
  for a in x['arms'].values():total.update(a)
 print(json.dumps(dict(owners=o,total=dict(total),actual_added_native_ticks=0,forecast_only=True),indent=2))
