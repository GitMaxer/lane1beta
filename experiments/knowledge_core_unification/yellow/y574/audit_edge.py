"""Independent archive replay of native selected feedback and ordered sum."""
from fractions import Fraction as F
import numpy as np
from experiments.knowledge_core_unification.yellow.y485.online import digest,unpack
from experiments.knowledge_core_unification.yellow.y558.run import safety
from experiments.knowledge_core_unification.yellow.y570.audit import connector
from experiments.knowledge_core_unification.yellow.y574.edge import current_raw

def audit_edge(v,f,prev,cc,weight,action):
 assert v['weights']==weight and f['tick']==prev['tick']+1
 sp=unpack(prev['spikes']);assert set(map(int,v['previous']))==set(range(4))
 for z,r in v['previous'].items():
  z=int(z);assert np.array_equal(unpack(r),sp[z] if z in prev['active'] else np.zeros_like(sp[z]))
 assert set(map(int,v['columns']))==set(f['active']);edges=set();changed=0
 for r in v['edges']:
  e=tuple(r['edge']);assert e in cc and e not in edges and r['tick']==[f['tick']]*2 and np.array_equal(unpack(r['input']),unpack(v['previous'][str(e[0])]))
  edges.add(e);connector(cc[e],r)
  if action and e==tuple(action['edge']):
   raw={**r,'gain':1.,'delivered':r['raw']};want=current_raw(raw,action);changed+=1
  else:assert r['gain']==1.;want=unpack(r['raw'])
  assert r['gain']==(1.5 if action and e==tuple(action['edge']) else 1.) and np.array_equal(want,unpack(r['delivered']))
 assert changed==int(action is not None) and F(*v['cost'])==(F(*action['cost']) if action else F(0))
 for z,c in v['columns'].items():
  z=int(z);er=[r for r in v['edges'] if r['edge'][1]==z];assert [r['edge'] for r in er]==c['edges'] and {tuple(r['edge']) for r in er}=={(i,z) for i in ((z-1)%4,(z-2)%4)}
  x=np.zeros_like(unpack(c['x_fb']))
  for r in er:x=x+unpack(r['delivered'])
  if v['broadcast'] is not None:x=x+unpack(v['broadcast'])[None,:]
  assert np.array_equal(x,unpack(c['x_fb'])) and np.array_equal(unpack(c['spikes']),unpack(f['spikes'])[z])
