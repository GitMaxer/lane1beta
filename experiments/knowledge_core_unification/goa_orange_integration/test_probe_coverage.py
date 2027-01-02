import numpy as np
import pytest
from .probe_coverage import coverage_order

def test_explicit_coverage_deterministic_and_no_answer_input():
    rng=np.random.default_rng(6323);x=rng.normal(size=(64,2));v=rng.uniform(-1,1,64);ids=np.arange(0,64,2)
    for policy in ('facility','stratified'):
        p=coverage_order(x,ids,v,tolerance=.2,policy=policy)
        assert p==coverage_order(x,ids[::-1],v,tolerance=.2,policy=policy)
        assert len(set(p.indices))==4 and set(p.indices)<=set(ids)and not p.execution_permitted
        if policy=='stratified':assert all(abs(v[i])>.2 for i in p.indices)
        changed=x.copy();changed[1::2]+=1e6
        assert p==coverage_order(changed,ids,v,tolerance=.2,policy=policy)
    with pytest.raises(ValueError):coverage_order(x,np.array([1,1,2,3]),v,tolerance=.2)
    with pytest.raises(ValueError):coverage_order(x,np.array([1,2,3]),v,tolerance=.2)
