import numpy as np
import pytest
import torch
from tools.probes.deep_research.native_evidence_phase import inject_evidence,evidence_cue

def test_phase_evidence_preserves_supported_and_role_payload():
    p={"center":torch.zeros(3,64,dtype=torch.float64),"rms":torch.tensor([0.,.75,0.],dtype=torch.float64)}
    a=np.zeros((3,64));a[1,2]=.35
    b,s=inject_evidence(a,2,p,1,admitted=False)
    assert b is a and s==2
    b,s=inject_evidence(a,2,p,1,admitted=True)
    assert s==2 and np.array_equal(a[1:],b[1:]) and np.linalg.norm(b[0])==pytest.approx(.75)
    c,_=inject_evidence(a,2,p,1,admitted=True)
    assert np.array_equal(b,c)
    assert not np.any(a[0])
    with pytest.raises(ValueError):inject_evidence(b,2,p,1,admitted=True)
