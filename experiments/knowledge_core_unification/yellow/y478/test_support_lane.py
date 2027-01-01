import numpy as np,pytest,torch
from dataclasses import replace
from types import SimpleNamespace
from experiments.knowledge_core_unification.hkb.bound_world import world,HOME
from experiments.knowledge_core_unification.hkb.superposition import Memory
from experiments.knowledge_core_unification.yellow.y427.authority import QualifiedPacket
from experiments.knowledge_core_unification.yellow.y436.minimax_schedule import PacketPin,inverse
from .support_lane import build,schedule,coords

def tree():
 k=7;d=128;mask=torch.tensor(np.arange(d)%k);w=torch.ones((k,d),dtype=torch.float32)*.2
 return SimpleNamespace(k=k,d=d,w_syn=w,mask=mask,w_branch_cascade=torch.eye(k),enable_deep_7level=True)

def test_exact_positive_only_support_and_h_immutable():
 w=world(37561,12);m=Memory.acquire(w.body,('sense',),width=256,seed=27561);q=next(q for n in sorted(w.states) if all(coords(q:=QualifiedPacket.issue(m,(*HOME,'sense','agent',n,'patient')),m)));p=q.validate(m);raw=p.payload;trees=(tree(),tree());op=np.ones((8,2,7),bool);r=build(q,m,trees,op);r.verify(q,m,trees);assert r.positive==coords(q,m) and sum(map(len,r.positive))<32 and not r.edges
 pin=PacketPin.capture(q,m);ds,s=schedule(r,q,m,trees,pin,.9);a=inverse(r.temporal,ds,s);assert np.max(abs(a-p.h().reshape(2,128)))<1e-14 and q.validate(m).payload==raw
 with pytest.raises(ValueError):replace(r,positive=((),())).verify(q,m,trees)
 q2=next(QualifiedPacket.issue(m,(*HOME,'sense','agent',n,'patient')) for n in sorted(w.states) if n!=q.address[5]);with_bad=replace(r,source_pin=q2.packet.source_pin)
 with pytest.raises(ValueError):with_bad.verify(q,m,trees)
 with pytest.raises(ValueError):r.verify(q2,m,trees)

def test_insufficient_actual_opportunity_refusal():
 w=world(37561,12);m=Memory.acquire(w.body,('sense',),width=256,seed=27561);q=next(q for n in sorted(w.states) if all(coords(q:=QualifiedPacket.issue(m,(*HOME,'sense','agent',n,'patient')),m)))
 with pytest.raises(ValueError):build(q,m,(tree(),tree()),np.zeros((8,2,7),bool))

def test_frozen_support_prefix_planning():
 import json
 from pathlib import Path
 a=json.loads(Path(__file__).with_name('actual.json').read_text());r=[v for p in a for v in p['records']];assert len(r)==6 and all(v['full']==16 and v['horizon']==8 and v['planned_slots']==v['required_positive'] and v['structural_zero_count']+v['required_positive']==256 and v['configured_inverse_error']<1e-14 for v in r)
