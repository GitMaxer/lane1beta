import torch
from projector_guard import build_basis,residual,audit_scores

def test_observed_span_projection():
 torch.manual_seed(19)
 rows=[torch.randn(8)for _ in range(3)]
 Q,s=build_basis(rows)
 x=torch.randn(8)
 v=residual(x,Q)
 assert float((Q.T@v.double()).norm())<1e-6
 W=torch.randn(8,31);before=audit_scores(W,Q);W.add_(torch.outer(v,torch.randn(31)),alpha=.1);after=audit_scores(W,Q)
 assert float((after-before).abs().max())<1e-6
 assert torch.isfinite(W).all()

if __name__=='__main__':test_observed_span_projection();print('PASS: isolated projection algebra')
