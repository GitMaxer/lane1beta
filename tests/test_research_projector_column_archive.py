import torch,pytest,hashlib
from test_research_subspace_revision import fixture
from ziwago.research.projector_column_archive import encode,decode
from ziwago.organism.trainer_handoff import data_sha256
def test_exact_column_bytes_and_collision():
    l,_=fixture();x=torch.zeros(4,3);x[0,2]=-0.
    raw,h,r=encode(l,x)
    assert r["unique_columns"]==2
    y=decode(l,raw,expected_sha256=h,expected_weight_sha256=data_sha256(x))
    assert data_sha256(y)==data_sha256(x)
def test_tamper_and_coordinate_veto():
    l,_=fixture();x=torch.randn(4,3);raw,h,_=encode(l,x)
    b=raw[:-1]+bytes([raw[-1]^1])
    with pytest.raises(ValueError):decode(l,b,expected_sha256=hashlib.sha256(b).hexdigest(),expected_weight_sha256=data_sha256(x))
    l.token_ids=[1,0,2]
    with pytest.raises(ValueError):decode(l,raw,expected_sha256=h,expected_weight_sha256=data_sha256(x))
