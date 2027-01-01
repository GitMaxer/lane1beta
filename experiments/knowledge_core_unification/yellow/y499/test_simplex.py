import numpy as np,pytest
from dataclasses import replace
from experiments.knowledge_core_unification.hkb.bound_world import world,HOME
from experiments.knowledge_core_unification.hkb.superposition import Memory
from experiments.knowledge_core_unification.yellow.y427.authority import QualifiedPacket
from experiments.knowledge_core_unification.yellow.y436.minimax_schedule import PacketPin
from .simplex import build,transport,reconstruct

def fixture():
 w=world(37561,12);m=Memory.acquire(w.body,('sense',),width=256,seed=27561);q=QualifiedPacket.issue(m,(*HOME,'sense','agent','held-0','patient'));return m,q

def test_exact_simplex_closure_no_direct_copy():
 m,q=fixture();p=build(q,m);pin=PacketPin.capture(q,m);h=q.packet.h().ravel();raw=q.packet.payload;d=transport(p,q,m,pin).ravel();assert q.validate(m).payload==raw and np.count_nonzero(d)==len(p.measured) and len(p.derived)==4
 r=reconstruct(p,q,m,pin,p.measured,d[list(p.measured)],physical_source_sha='a'*64,scope='synthetic_fixture');assert r.status=='synthetic_fixture' and r.max_error<=1e-8 and len(r.observed_positions)+len(r.derived_positions)+len(r.structural_zeros)==256
 # Physical read subset cannot be called a full observation.
 with pytest.raises(ValueError):transport(replace(p,drive_sha='0'*64),q,m,pin)
 rr=reconstruct(p,q,m,pin,p.measured[:-1],d[list(p.measured[:-1])],physical_source_sha='a'*64,scope='synthetic_fixture');assert rr.status=='refused'

def test_wrong_actual_values_refuse_not_fill():
 m,q=fixture();p=build(q,m);pin=PacketPin.capture(q,m);v=transport(p,q,m,pin).ravel()[list(p.measured)].copy();v[0]+=.01;r=reconstruct(p,q,m,pin,p.measured,v,physical_source_sha='b'*64,scope='synthetic_fixture');assert r.status=='refused' and r.values is None

def test_frozen_actual_archived_subset_reconstruction():
 import json
 from pathlib import Path
 a=json.loads(Path(__file__).with_name('actual.json').read_text())['summary'];assert a['Y487']['actual_qualified']==10 and a['Y487']['algebraic_reconstruction_pass']==10 and a['Y487']['old_positive']==138 and a['Y487']['planned_measured']==90
 assert a['Y494']['actual_qualified']==24 and a['Y494']['algebraic_reconstruction_pass']==22 and a['Y494']['old_batches']==99 and a['Y494']['new_batches']==81
