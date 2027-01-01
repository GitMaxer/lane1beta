import copy
import numpy as np
import pytest
from fractions import Fraction as F
from experiments.knowledge_core_unification.yellow.y485.test_online import fixture,Policy,frame
from experiments.knowledge_core_unification.yellow.y485.online import begin,unpack,pack
from experiments.knowledge_core_unification.yellow.y507 import route
from experiments.knowledge_core_unification.yellow.y505.lattice import exact

def step(p,s,m,ev,base=0.):
 d=route.propose(p,s,Policy(),[{'yes':True}]*2,tick=s.next_tick,mode=m);ds=[route.deliver(p,d,z,np.full((1,128),base,dtype='f4')) for z in range(2)]
 rb=[(unpack(v['realized'])[list(p.electrodes[z])]*np.asarray(p.gains[z])).tolist() for z,v in enumerate(ds)]
 return route.transition(p,s,d,ds,frame(s.next_tick,ev),rb)
def test_exact_current_common_and_events():
 p,_=fixture();rows=[]
 for m in ('correct','sham'):
  s=begin(p,0);rs=[]
  for _ in range(2):
   s,r=step(p,s,m,[True,True]);rs.append(r)
   for d in r['deliveries']:
    x=unpack(d['base']).ravel();y=unpack(d['actual_input']).ravel();assert sum((exact(v)-exact(k) for k,v in zip(x,y)),F(0))==F(*d['mass'])
  assert s.status=='support_complete';rows.append(rs)
 assert route.compare_strict(*rows)['strict'] and route.compare_strict(*rows)['matched_contrasting_ticks']>0
 s=begin(p,0);s,r=step(p,s,'correct',[False,True]);assert s.cursor==(0,1) and r['reason'][0]=='missing_current_event'
def test_refuse_tampering_and_shadow():
 p,_=fixture();s=begin(p,0);d=route.propose(p,s,Policy(),[{'yes':True}]*2,tick=1,mode='correct');ds=[route.deliver(p,d,z,np.zeros((1,128),dtype='f4')) for z in range(2)];fake=copy.deepcopy(ds);fake[0]['actual_input']=pack(np.ones((1,128),dtype='f4'))
 with pytest.raises(ValueError):route.transition(p,s,d,fake,frame(1,[True,True]),[None,None])
 with pytest.raises(ValueError):route.propose(p,s,Policy(),[{'yes':True}]*2,tick=1,mode='stock_shadow')

def test_actual_scope():
 import json
 from pathlib import Path
 d=json.loads(Path(__file__).with_name('actual.json').read_text());s=d['summary'];assert d['physical_ticks']==1332 and d['independent_teaching_ticks']==20 and d['native_inverses']==88 and d['max_inverse_delta']==0
 assert s['real']['correct']['qualified']==s['fp32']['correct']['qualified']==8 and s['real']['sham']['qualified']==s['fp32']['sham']['qualified']==0
 assert s['real']['exact_real_total_equal']==12 and s['fp32']['exact_real_total_equal']==4 and s['real']['strict_window_pairs']==7 and s['real']['strict_contrasting_correct']==6
 assert s['real']['correct']['new_exact_calls']+s['real']['sham']['new_exact_calls']==44
