"""Independent archived native four-zone joint-action qualification audit.
Local comparator input/pool hashes are compared across actual same-root
witnesses, not reconstructed from unpublished owner tensor contents.
Actual branch inverse independently recomputed from local tree witness.
"""
import json,sys,hashlib
from pathlib import Path
from dataclasses import asdict
from fractions import Fraction as F
import numpy as np
from experiments.knowledge_core_unification.hkb.bound_world import world,HOME
from experiments.knowledge_core_unification.hkb.superposition import Memory
from experiments.knowledge_core_unification.yellow.y427.authority import QualifiedPacket
from experiments.knowledge_core_unification.yellow.y473.sparse_codec import valid
from experiments.knowledge_core_unification.yellow.y485.online import digest,unpack,exact_sum,pair,unpair
from experiments.knowledge_core_unification.yellow.y503.audit import inverse
from experiments.knowledge_core_unification.yellow.y556.map import choose,bind,inverse_numeric
from experiments.knowledge_core_unification.yellow.y557.plan import build,start,pending,choices,propose,events,transition
from experiments.knowledge_core_unification.yellow.y558.run import safety
from experiments.knowledge_core_unification.yellow.y560.audit import audit_arm
from experiments.knowledge_core_unification.yellow.y558.audit import tree,eq
from experiments.knowledge_core_unification.yellow.y561.staged import Scope,LocalLimits,SharedLimits,prepare,before_apply,after_apply,stock_receipt,actual_local_group,exact_lazy,verify_prepared

from experiments.knowledge_core_unification.yellow.y561.audit import joint_audit
def audit(path):
 b=path.read_bytes();doc=json.loads(b);assert doc['status']=='complete' and doc['seed'] in (28401,28403,28407) and doc['tick_units']==768 and doc['cumulative_units']==6144 and doc['include_sham']
 seed=doc['seed'];w=world(seed+20000,12);m=Memory.acquire(w.body,('sense',),width=512,seed=seed);tt=[tree(t) for t in doc['trees']];caps=tuple(len(valid(t)) for t in tt)
 assert tuple(doc['capacities'])==caps and doc['top_k']==2 and doc['training_ticks']>=0 and len(doc['warmup'])==8
 assert doc['extra_prep_ticks']==32 and len(doc['extra_prep'])==32 and [f['tick'] for f in doc['extra_prep']]==list(range(doc['warmup'][-1]['tick']+1,doc['warmup'][-1]['tick']+33)) and doc['rest_clock']==[doc['extra_prep'][-1]['tick']]*2
 prep_own=[sum(events(f,f['tick'],4,2)) for f in doc['extra_prep']]
 out=dict(seed=seed,status='complete',raw_sha=hashlib.sha256(b).hexdigest(),training_ticks=doc['training_ticks'],warmup_ticks=8,extra_prep_ticks=32,prep_own_events=prep_own,prep_weight_equal=doc['prep_before_weight']==doc['prep_after_weight'],capacities=caps,sources=[]);tc=doc['training_ticks']+8+32;ts=0
 for a,name in zip(doc['sources'],sorted(w.states)[:2],strict=True):
  q=QualifiedPacket.issue(m,(*HOME,'sense','agent',name,'patient'));assert a['source']==name and a['source_pin']==q.packet.source_pin and a['h_sha']==q.packet.h_sha and q.width==512
  if a['status']=='geometry_refused':
   try:g=choose(q.packet.h()>0,caps,safety(a['initial_chemistry']),active_cap=2);build(q,m,g,tt)
   except ValueError:pass
   else:raise ValueError('unreproduced geometry refusal')
   out['sources'].append(dict(source=name,status=a['status']));continue
  g=choose(q.packet.h()>0,caps,safety(a['initial_chemistry']),active_cap=2);cs,p=build(q,m,g,tt);assert eq(asdict(g),a['g']) and eq(asdict(p),a['plan']) and eq([asdict(c) if c else None for c in cs],a['codecs'])
  o=dict(source=name,h_sha=q.packet.h_sha,g_sha=g.identity,arms={});out['sources'].append(o)
  for label,mode in [('stock','correct'),('joint','correct'),('joint_sham','sham')]:
   v=a['arms'][label];u=audit_arm(doc,q,m,g,cs,p,mode,v) if label=='stock' else joint_audit(doc,q,m,g,cs,p,mode,v);o['arms'][label]=u;tc+=u['committed'];ts+=u['speculative']
  no=a['stock_no_drive'];assert no['scope']=='actual_neutral_stock_no_branch_control' and no['physical_ticks']==a['arms']['joint']['route_ticks'] and no['start']==doc['rest_clock'] and [f['tick'] for f in no['frames']]==list(range(no['start'][0]+1,no['start'][0]+no['physical_ticks']+1));tc+=no['physical_ticks']
  o['stock_no_drive']=dict(ticks=no['physical_ticks'],own_events=sum(sum(events(f,f['tick'],4,2)) for f in no['frames']),field_authority=False)
  assert len({k['baseline'] for k in o['arms'].values()})==1
  u,v=o['arms']['joint'],o['arms']['joint_sham'];o['joint_sham_matched']=dict(same_start=u['baseline']==v['baseline'],same_mass=F(*u['mass'])==F(*v['mass']),same_window=u['committed']==v['committed'],same_tonic=u['tonic_units']==v['tonic_units'])
 assert tc==doc['physical_ticks'] and ts==doc['preview_ticks'];out.update(committed=tc,speculative=ts);return out
if __name__=='__main__':print(json.dumps(audit(Path(sys.argv[1])),indent=2))
