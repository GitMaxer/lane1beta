import torch,pytest
from position_guard import direction
@pytest.mark.parametrize('mode,expected',[('onset_only',[True,False,False]),('continuation_only',[False,True,False]),('eos_only',[False,False,True]),('content_only',[True,True,False])])
def test_native_position_gating(mode,expected):
 U=torch.randn(11,7);B=torch.zeros(1,11)
 for (onset,target),admit in zip([(True,2),(False,3),(False,99)],expected):
  r,m=direction(U,B,mode,onset,target,99)
  assert m['admitted']==admit
  assert torch.equal(r,U if admit else torch.zeros_like(U))
def test_invalid_mode():
 with pytest.raises(ValueError):direction(torch.ones(3,3),torch.zeros(1,3),'other',True,2,99)
