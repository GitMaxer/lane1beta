import torch,pytest
from ziwago.research.projector_column_compute import compile_columns
from ziwago.organism.trainer_handoff import data_sha256
def test_gather_all_columns():
    w=torch.tensor([[1.,2.,1.],[2.,4.,2.]])
    c=compile_columns(w,expected_sha256=data_sha256(w));x=torch.tensor([[2.,1.]])
    assert c.report()["unique_columns"]==2
    assert torch.equal(c.score(x),x@w)
    with pytest.raises(ValueError):c.score(torch.tensor([float("nan"),1.]))
def test_reject_wrong_original():
    with pytest.raises(ValueError):compile_columns(torch.ones(3,3),expected_sha256="wrong")
