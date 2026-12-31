import torch,pytest
from types import SimpleNamespace
from .registration import appended_rms
def test_prefix_and_refusal():
    core=SimpleNamespace(token_ids=[1,2,7],w_projector=torch.zeros(4,3),_projector_rms_state=torch.tensor([.01,.02]))
    before=core._projector_rms_state.clone()
    out=appended_rms(core,[1,2])
    assert torch.equal(out[:2],before) and out[2]==0
    assert torch.equal(core._projector_rms_state,before)
    with pytest.raises(ValueError):appended_rms(core,[2,1])
    core._projector_rms_state[0]=-1
    with pytest.raises(ValueError):appended_rms(core,[1,2])
