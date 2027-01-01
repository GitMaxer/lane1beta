"""Portable structural and source receipt checks, no native owner restoration."""
import json
from hashlib import sha256
import numpy as np
from experiments.knowledge_core_unification.yellow.y442.physio_cover import unpack
from experiments.knowledge_core_unification.yellow.y475.joint_dose import mass,rational,verify_base
from experiments.knowledge_core_unification.yellow.y427.authority import QualifiedPacket
from experiments.knowledge_core_unification.yellow.y459.capture import fixture
from experiments.knowledge_core_unification.hkb.bound_world import HOME
from experiments.knowledge_core_unification.yellow.y478.support_lane import coords

def check(doc):
 assert doc['status']=='complete' and doc['B_restored_exact'] and len(doc['cases'])==4 and doc['neutral_order']==['Report the recorded observation.']
 w,m,_,_,held=fixture(doc['seed']);assert m.generation==doc['memory_generation']
 result=[]
 for p,c in zip(doc['cases'],held,strict=True):
  assert p['case']==json.loads(json.dumps(c)) and p['lexical']['baseline_reproduced'] and p['lexical']['same_scores']
  q=QualifiedPacket.issue(m,(*HOME,'sense','agent',c['source'],'patient'));packet=q.validate(m);n=int((packet.h()>0).sum());assert p['source_pin']==packet.source_pin and p['field_sha']==packet.h_sha
  r={};state={};masses={}
  if 'support_plan' in p:
   sp=p['support_plan'];assert sp['positive']==[list(v) for v in coords(q,m)] and sp['declared_structural_zeros']==256-n and not sp['edges']
  for arm in p['arms']:
   mode=arm['mode'];lg=arm['carrier'][0];r[mode]=arm['status']
   if arm['status']!='complete':continue
   assert lg['physical_ticks']==8 and lg['end']==[x+8 for x in lg['start']]
   run=lg['run'];assert run['physical_ticks']==8 and run['source']==packet.source_pin
   rec=lg['receipt'];ms=[]
   for z,rows in enumerate(run['rows']):
    assert len(rows)==8
    for i,x in enumerate(rows):
     d=unpack(x['delivered']).reshape(-1);y=unpack(x['realized']).reshape(-1);assert np.array_equal(d,y) and x['index']==i
     if mode=='extra_lexical':assert not np.any(d)
     elif np.any(d):
      slot=p['joint_plan']['slots'][z][i];verify_base(unpack(x['raw_input']),d,slot['meta'],1 if mode=='sham' else 0)
     ms.append(rational(mass(y)))
   if rec is not None and rec['status']=='qualified_support_assisted':
    assert rec['source_pin']==packet.source_pin and rec['field_sha']==packet.h_sha and rec['generation']==m.generation and rec['observed']==rec['assigned']==n and rec['declared_zero_count']==256-n
    v=np.frombuffer(bytes.fromhex(rec['values']),'<f8');h=packet.h().ravel();assert np.all(v[h==0]==0) and float(np.max(abs(v-h)))<=1e-4 and rec['max_error']<=1e-4
   state[mode]=(lg['carrier_end_sha'],lg['carrier_rng']);masses[mode]=ms
  matched=('carrier_lexical','measured','mask_only','neutral')
  if all(k in state for k in matched):assert len({state[k] for k in matched})==1 and all(masses[k]==masses[matched[0]] for k in matched)
  result.append(dict(case=c['id'],statuses=r,positive=n))
 return result
