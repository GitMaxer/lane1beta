import numpy as np
import pytest
from tools.probes.deep_research.native_contextual_role import _fingerprints
from tools.probes.deep_research.native_role_source_support import RoleSource,RoleSourceInventory

def test_support_only_selected_input_role():
    v=np.eye(64,dtype=np.float32)[:4];tok=_fingerprints(v)
    i=RoleSourceInventory.from_rows([RoleSource("a",tok[1],"b"*64)])
    assert i.observe_role(v,1,local_status="unique")["status"]=="supported"
    assert i.observe_role(v,2,local_status="unique")["status"]=="unobserved"
    assert i.observe_role(v,None,local_status="ambiguous")["status"]=="unresolved_role"
    assert RoleSourceInventory.from_rows([]).observe_role(v,1,local_status="unique")["status"]=="unobserved"
    with pytest.raises(ValueError):i.observe_role(v,1,local_status="ambiguous")

def test_conflicting_active_head_never_known():
    v=np.eye(64,dtype=np.float32)[:3];t=_fingerprints(v)[1]
    aa=RoleSource("a",t,"a"*64);bb=RoleSource("b",t,"b"*64)
    g=RoleSourceInventory.from_rows([aa,bb])
    assert g.observe_role(v,1,local_status="unique")["status"]=="conflicting"
    with pytest.raises(ValueError):RoleSourceInventory.from_rows([aa,aa])
