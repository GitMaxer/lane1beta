import numpy as np,pytest,torch
from types import SimpleNamespace
from dataclasses import replace
from experiments.knowledge_core_unification.hkb.bound_world import world,HOME
from experiments.knowledge_core_unification.hkb.superposition import Memory
from experiments.knowledge_core_unification.yellow.y427.authority import QualifiedPacket
from experiments.knowledge_core_unification.yellow.y436.minimax_schedule import PacketPin
from experiments.knowledge_core_unification.yellow.y478.support_lane import coords
from .flex import Column,plan,build,schedule,inverse

def tree(missing):
 k=7;d=128;mask=torch.tensor(np.arange(d)%7);w=torch.ones((k,d),dtype=torch.float32)*.2
 for j in missing:w[j,:]=-.1
 return SimpleNamespace(k=k,d=d,w_syn=w,mask=mask,w_branch_cascade=torch.eye(k),enable_deep_7level=True)

def test_variable_lanes_zero_column_no_fake_branch():
 trees=(tree(range(7)),tree({3}));cs=(Column.fit(trees[0],()),Column.fit(trees[1],tuple(range(12))));op=np.zeros((4,2,7),bool);op[0,1]=True;op[2,1]=True;mp=plan(cs,op);assert not mp.assignments[0] and len(mp.assignments[1])==12 and all(cs[1].actual_branches[b]!=3 for _,t,b in mp.assignments[1]);assert sum(mp.counts[0])==0
 with pytest.raises(ValueError):Column.fit(trees[0],(1,))
 with pytest.raises(ValueError):plan(cs,np.zeros_like(op))

def test_current_positive_support_actual_hkb():
 w=world(37561,12);m=Memory.acquire(w.body,('sense',),width=256,seed=27561);q=next(QualifiedPacket.issue(m,(*HOME,'sense','agent',n,'patient')) for n in sorted(w.states));p=q.validate(m);before=p.payload;trees=(tree({3}),tree({4,6}));op=np.ones((4,2,7),bool);mp=build(q,m,trees,op);ds,s=schedule(mp,q,m,trees,PacketPin.capture(q,m),.9);assert np.max(abs(inverse(mp,ds,s)-p.h().reshape(2,128)))<1e-14 and q.validate(m).payload==before
 with pytest.raises(ValueError):replace(mp,field_sha='0'*64).verify(q,m,trees)

def test_frozen_actual_empty_column_geometry():
 import json
 from pathlib import Path
 a=json.loads(Path(__file__).with_name('actual.json').read_text());assert a['summary']==dict(cases=90,empty=2,empty_with_original_map=2,empty_admitted=2,all_admitted=69,admitted8=59,admitted16=10,admitted24=0)
