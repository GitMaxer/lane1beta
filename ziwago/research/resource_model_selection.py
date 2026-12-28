"""Research-only bounded resource model expansion and training-source selection."""
from __future__ import annotations
import torch

def bounded_step(theta,J,residual,lower,upper,damping=1e-7,step=.8):
    if J.ndim!=2 or len(J)!=len(residual) or J.shape[1]!=len(theta) or lower.shape!=theta.shape or upper.shape!=theta.shape or not torch.isfinite(J).all() or not torch.isfinite(residual).all() or not (lower<upper).all() or not 0<damping or not 0<step<=1:raise ValueError("invalid bounded resource model")
    a=J.double();r=residual.double();G=a.T@a/len(a);g=a.T@r/len(a)
    delta=torch.linalg.solve(G+damping*torch.eye(len(theta),dtype=torch.float64),g)
    out=torch.maximum(lower.double(),torch.minimum(upper.double(),theta.double()-step*delta))
    sv=torch.linalg.svdvals(a);return out.float(),dict(rank=int((sv>max(float(sv[0])*1e-6,1e-12)).sum()),singular_values=sv.tolist(),gradient_norm=float(g.norm()),at_bound=int(((out==lower.double())|(out==upper.double())).sum()))

def select_expansion(base_mse,expanded_mse):
    if not 0<=base_mse<float("inf") or not 0<=expanded_mse<float("inf"):raise ValueError("invalid training validation")
    # Frozen evidence rule, not fitted on reserve.
    return "expanded" if expanded_mse<.5*base_mse and base_mse-expanded_mse>1e-8 else "base"
