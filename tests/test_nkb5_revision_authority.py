"""Use actual source authority independently of any native speech result."""
from dataclasses import replace
import numpy as np
import pytest
from experiments.knowledge_core_unification.yellow.y575 import run as y575
from experiments.knowledge_core_unification.yellow.y427.authority import QualifiedPacket
from experiments.knowledge_core_unification.hkb.bound_world import record
from experiments.knowledge_core_unification.nkb2_coordinate.receiver import carrier
from experiments.knowledge_core_unification.nkb5_trajectory.authority import qualify_revision
from ziwago.memory.native_knowledge_core import Layout

@pytest.mark.parametrize('seed',[28461,28463])
def test_real_corroborated_revision_is_role_local_and_stale_refused(seed):
    body,m,states,sources,_,_=y575.fixture(seed);a,b=[x['id'] for x in sources];record(body,'obs-'+b,b,states[b]);m=m.refresh();layout=Layout()
    p=QualifiedPacket.issue(m,y575.key(a));q=QualifiedPacket.issue(m,y575.key(b));ha,_=carrier(m,p.address,layout);hb,_=carrier(m,q.address,layout)
    record(body,'obs-'+a,a,{k:tuple(v[i] for i in (1,2,0)) for k,v in states[a].items()},revision=1);m2=m.refresh();p2=QualifiedPacket.issue(m2,p.address);q2=QualifiedPacket.issue(m2,q.address)
    ev=qualify_revision(m2,p,p2,layout);h2,_=carrier(m2,p.address,layout);hb2,_=carrier(m2,q.address,layout)
    assert ev.groups==2 and ev.role=='relation' and ev.carrier==h2.fingerprint and ev.delta>1e-8
    assert np.array_equal(ha.fields[0],h2.fields[0]) and np.array_equal(ha.fields[2],h2.fields[2]) and np.linalg.norm(ha.fields[1]-h2.fields[1])>1e-6
    assert q.pins==q2.pins and all(np.allclose(x,y,atol=1e-8) for x,y in zip(hb.fields,hb2.fields))
    with pytest.raises(ValueError):p.validate(m2)
    with pytest.raises(ValueError):qualify_revision(m2,q,p2,layout)
    with pytest.raises(ValueError):qualify_revision(m2,p,replace(p2,pins=p2.pins[:1]),layout)
    with pytest.raises(ValueError):qualify_revision(m2,q,q2,layout)
