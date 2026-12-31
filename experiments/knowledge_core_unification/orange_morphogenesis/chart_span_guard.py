"""M109 analytic protection of an entire current chart, not only old examples.

Chart predicts mean + row(alpha) coefficients. Its possible M outputs
lie in span(mean, alpha rows), and signed-permutation binding preserves
that span exactly. Native rich normalization/amplitude are scalar;
basal 64D weights are frozen. Per-branch analogues of these spans are
protected, together with actual old physical training inputs.
"""
import numpy as np
import torch
from .branch_subspace_guard import BranchGuard

def span_inputs(charts,width,encode,*,dtype=torch.float32,amplitude=12.):
    if not charts or not np.isfinite(amplitude) or amplitude<=0:raise ValueError('qualified chart span')
    out=[]
    for c in charts:
        # Ridge zero has no alpha rows; mean alone suffices.
        for x in (c.mean,)+tuple(c.alpha):
            v=np.asarray(encode(c,np.asarray(x,float)),float)
            if v.shape!=(width,) or not np.isfinite(v).all():raise ValueError('finite chart span isometry')
            norm=np.linalg.norm(v)
            if norm>1e-12:out.append(torch.as_tensor(np.concatenate((np.zeros(64),amplitude*v/norm)),dtype=dtype)[None,:])
    if not out:raise ValueError('nonzero chart span')
    return out

def chart_guard(tree,old_inputs,charts,encode,*,amplitude=12.):
    return BranchGuard(tree,list(old_inputs)+span_inputs(charts,tree.d-64,encode,dtype=tree.w_syn.dtype,amplitude=amplitude))
