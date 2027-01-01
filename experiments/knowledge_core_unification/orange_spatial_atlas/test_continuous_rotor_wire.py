import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from .adaptive_rotor_segments import prefix
from .optimal_rotor_segments import costs,solve,encode_plan
from .continuous_rotor_wire import ContinuousRotorWire

def test_time_cost_exact_and_independent_query_grid():
    rng=np.random.default_rng(42);t=np.r_[0.,np.cumsum(rng.uniform(.02,.12,12))]
    p=prefix(rng.normal(size=(12,3))*.4);s,m=costs(p,t)
    for a in range(12):
        for b in range(a+1,13):
            f=(t[a:b+1]-t[a])/(t[b]-t[a]);q=p[b]*p[a].inv()
            v=Rotation.from_rotvec(f[:,None]*q.as_rotvec())*p[a]
            e=(v*p[a:b+1].inv()).magnitude();assert abs(s[a,b]-e@e)<1e-11
    c=encode_plan(p,solve(s,m,6),4);wire=ContinuousRotorWire.encode(c,t);r=ContinuousRotorWire.parse(wire.wire())
    assert len(wire.wire())==6+4*18
    q=r.evaluate(np.linspace(0,1,77));assert len(q)==77 and (q[-1]*p[-1].inv()).magnitude()<1e-6
    with pytest.raises(ValueError):ContinuousRotorWire.parse(wire.wire()+b'\0')
