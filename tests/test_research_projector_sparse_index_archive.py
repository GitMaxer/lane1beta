import torch,pytest,hashlib
from types import SimpleNamespace
from ziwago.research.projector_sparse_index_archive import encode,decode
from ziwago.organism.trainer_handoff import data_sha256
def test_sparse_default_and_vocab_binding():
    l=SimpleNamespace(architecture_id="x",d_features=4,token_ids=list(range(1000)),w_projector=torch.zeros(4,1000));x=l.w_projector.clone();x[:,3]=1.;x[0,7]=-0.
    raw,h,s=encode(l,x)
    assert s["mapping"]=="sparse" and s["unique_columns"]==3 and s["exceptions"]==2
    assert data_sha256(decode(l,raw,expected_sha256=h,expected_weight_sha256=data_sha256(x)))==data_sha256(x)
    l.token_ids[0],l.token_ids[1]=l.token_ids[1],l.token_ids[0]
    with pytest.raises(ValueError):decode(l,raw,expected_sha256=h,expected_weight_sha256=data_sha256(x))
def test_dense_choice_and_tamper():
    l=SimpleNamespace(architecture_id="x",d_features=4,token_ids=list(range(20)),w_projector=torch.zeros(4,20));x=torch.randn(4,20)
    raw,h,s=encode(l,x);assert s["mapping"]=="dense"
    b=raw[:-1]+bytes([raw[-1]^1])
    with pytest.raises(ValueError):decode(l,b,expected_sha256=hashlib.sha256(b).hexdigest(),expected_weight_sha256=data_sha256(x))
