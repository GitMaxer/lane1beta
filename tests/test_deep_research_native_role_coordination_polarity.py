import numpy as np
import pytest
from tools.probes.deep_research.native_role_coordination_polarity import fit_coordination_polarity,locate_coordination_polarity
from tools.probes.deep_research.native_contextual_role import _fingerprints
from tools.probes.deep_research.native_role_context_guard import ContextGuard

def test_learned_first_and_second_polarity_roles():
    T=np.eye(64,dtype=np.float32);pairs=[(4,5),(6,5),(4,7),(6,7)]
    amb=lambda a,b:T[[0,1,a,8,2,b,3]]
    first=lambda a,b:T[[0,1,a,9,10,2,b,3]]
    second=lambda a,b:T[[0,10,1,a,9,2,b,3]]
    g=ContextGuard((_fingerprints(T[[0]])[0],),4,4)
    m=fit_coordination_polarity([[amb(a,b) for a,b in pairs]],[[first(a,b) for a,b in pairs]],[[second(a,b) for a,b in pairs]])
    a=first(12,13);b=second(12,13)
    assert sorted(_fingerprints(a))==sorted(_fingerprints(b))
    assert locate_coordination_polarity(a,m,g)[0]==2
    assert locate_coordination_polarity(b,m,g)[0]==6
    assert locate_coordination_polarity(amb(12,13),m,g)[1]["status"]=="ambiguous"
    assert locate_coordination_polarity(T[[0,1,12,11,2,13,3]],m,g)[1]["status"]=="unresolved"
    with pytest.raises(ValueError):fit_coordination_polarity([[amb(a,b) for a,b in pairs]],[[first(a,b) for a,b in pairs]],[[first(a,b) for a,b in pairs]])
