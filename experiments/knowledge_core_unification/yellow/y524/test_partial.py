import numpy as np
import pytest
from experiments.knowledge_core_unification.yellow.y499.test_simplex import fixture
from experiments.knowledge_core_unification.yellow.y436.minimax_schedule import PacketPin
from experiments.knowledge_core_unification.yellow.y524.partial import close
def setup():
 m,q=fixture();p=PacketPin.capture(q,m);h=q.packet.h().ravel();return m,q,p,h
def test_missing_one_per_facet_is_constraint_not_physical():
 m,q,p,h=setup();positive=set(np.flatnonzero(h>0).tolist());omit=[max([4*i+j for j in range(3) if h[4*i+j]>0]) for i in range(64) if np.any(h[4*i:4*i+3]>0)];obs=tuple(sorted(positive-set(omit)));r=close(q,m,p,obs,h[list(obs)],scope='synthetic_fixture');assert r.status=='synthetic_fixture' and r.max_field_error<=1e-8 and set(r.derived)==set(omit) and not set(r.derived)&set(r.measured)
def test_missing_ordinal_fail_closed():
 m,q,p,h=setup();obs=tuple(np.flatnonzero(h>0).tolist());ordinal=next(i for i in obs if i%4==3);rest=tuple(i for i in obs if i!=ordinal);r=close(q,m,p,rest,h[list(rest)]);assert r.status=='refused' and ordinal in r.unresolved
 with pytest.raises(ValueError):close(q,m,p,obs[:-1]+(obs[-2],),h[list(obs)])
def test_wrong_measurement_refused():
 m,q,p,h=setup();obs=tuple(np.flatnonzero(h>0).tolist());v=h[list(obs)].copy();v[0]+=.01;r=close(q,m,p,obs,v);assert r.status=='refused'
