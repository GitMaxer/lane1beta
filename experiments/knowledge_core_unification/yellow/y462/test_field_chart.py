import numpy as np
import torch
import pytest
from experiments.knowledge_core_unification.hkb.bound_world import world,HOME
from experiments.knowledge_core_unification.hkb.superposition import Memory
from experiments.knowledge_core_unification.yellow.y427.authority import QualifiedPacket
from experiments.knowledge_core_unification.yellow.y436.minimax_schedule import PacketPin
from experiments.knowledge_core_unification.yellow.y456.lane import Receipt
from .field_chart import FieldChart

def test_source_only_continuous_geometry_and_pin():
 w=world(12345,12);m=Memory.acquire(w.body,('sense',),width=256,seed=12345);chart=FieldChart.fit(m,tuple(w.states));p=torch.arange(64,dtype=torch.float32)
 def mk(name):
  q=QualifiedPacket.issue(m,(*HOME,'sense','agent',name,'patient'));pin=PacketPin.capture(q,m);v=q.packet.h().reshape(-1).astype('<f8');r=Receipt('qualified_observation','synthetic fixture',q.packet.source_pin,q.generation,'map',q.packet.h_sha,'native',32,32,12,12,0.,v.tobytes(),(1,4,7));return q,pin,r
 q,a,r=mk('held-0');v,d=chart.transport(p,r,m,q,a);q2,b,r2=mk('held-1');u,e=chart.transport(p,r2,m,q2,b);assert torch.norm(v-u)>0.5 and np.argmax(d['coefficient'])!=np.argmax(e['coefficient'])
 with pytest.raises(ValueError):chart.transport(p,r,m,q2,b)
