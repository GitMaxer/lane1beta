"""Exact packed physical eligibility source integrity."""
import dataclasses,torch,pytest
from ziwago.research.cam_eligibility_frames import seal_eligibility,open_eligibility,eligibility_stamp_if_packed
from ziwago.organism.trainer_handoff import data_sha256

@pytest.mark.parametrize("kind,shape",[("zonal",(2,16,8)),("recurrent",(16,8))])
def test_exact_carrier(kind,shape):
    x=torch.zeros(shape);x.flatten()[2:4]=torch.tensor([-0.,.0625])
    p=seal_eligibility(x,17,kind);y=open_eligibility(p)
    assert data_sha256(y)==data_sha256(x) and len(p.data)<x.numel()*4
    assert eligibility_stamp_if_packed(p)[1]==17
    bad=dataclasses.replace(p,data=p.data[:-1]+bytes([p.data[-1]^1]))
    with pytest.raises(ValueError):open_eligibility(bad)
    with pytest.raises(ValueError):eligibility_stamp_if_packed(bad)

def test_invalid_eligibility_extent():
    with pytest.raises(ValueError):seal_eligibility(torch.ones(4,4).double(),1,"recurrent")
    with pytest.raises(ValueError):seal_eligibility(torch.ones(4,4).T,1,"recurrent")
    p=seal_eligibility(torch.ones(4,4),1,"recurrent")
    with pytest.raises(ValueError):open_eligibility(dataclasses.replace(p,shape=(4,5)))
