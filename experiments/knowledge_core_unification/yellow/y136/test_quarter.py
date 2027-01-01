import torch
from margin_guard import project
from stop_quarter import DOSE
def test_origin_feasible_quarter_of_original_protected_direction():
 g=torch.Generator().manual_seed(7)
 x=torch.randn(32,generator=g);A=torch.randn(12,32,generator=g);b=-torch.rand(12,generator=g).double()
 z,m=project(x,A.double(),b);q=z*DOSE
 assert DOSE==.25 and torch.all(A.double()@q.double()>=b-2e-6)
 assert q.norm()<=z.norm()*.250001
def test_quarter_is_not_changed_ce_or_scalar_gain():
 z=torch.tensor([1.,-.7,.0]);e=torch.tensor([-.2,.8,-.6]);g=.03
 assert torch.equal(torch.outer(z*DOSE,e)*g,(torch.outer(z,e)*g)*DOSE)
