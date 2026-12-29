import numpy as np
import pytest
from tools.probes.deep_research.native_role_coordination import fit_coordination,locate_coordination
from tools.probes.deep_research.native_contextual_role import _fingerprints
from tools.probes.deep_research.native_role_context_guard import ContextGuard

def test_independent_coordination_contrast_and_exclusion():
    table=np.eye(64,dtype=np.float32)
    seq=lambda c,a,b:table[[0,1,a,c,2,b,3]]
    pairs=[(4,5),(6,5),(4,7),(6,7)]
    m=fit_coordination([[seq(8,a,b) for a,b in pairs]],[[seq(9,a,b) for a,b in pairs]])
    g=ContextGuard((_fingerprints(table[[0]])[0],),4,4)
    assert locate_coordination(seq(8,12,13),m,g)["status"]=="ambiguous"
    assert locate_coordination(seq(9,12,13),m,g)["status"]=="exclusion"
    assert locate_coordination(seq(10,12,13),m,g)["status"]=="unresolved"
    assert locate_coordination(table[[11,1,12,8,2,13,3]],m,g)["status"]=="context_declined"
    with pytest.raises(ValueError):fit_coordination([[seq(8,4,5),seq(8,6,7),seq(8,12,13)]],[[seq(9,a,b) for a,b in pairs]])
