import numpy as np
import torch
from tracker import exact_norms,advance,tracked_errors
def test_observed_rank_one_sequence():
 r=np.random.default_rng(814);W=torch.from_numpy(r.normal(size=(64,101)).astype(np.float32));upper=exact_norms(W.numpy());Q=r.normal(size=(5,64))
 for _ in range(20):
  z=r.normal(size=64).astype(np.float32);e=r.normal(size=101).astype(np.float32);g=.01;S=Q@W.numpy().astype(np.float64);D=g*np.outer(Q@z.astype(np.float64),e.astype(np.float64));b=tracked_errors(upper,z,e,g,Q);upper=advance(upper,z,e,g)
  W.add_(torch.outer(torch.from_numpy(z),torch.from_numpy(e)),alpha=g)
  assert np.all(exact_norms(W.numpy())<=upper)and np.all(np.abs(Q@W.numpy().astype(np.float64)-(S+D))<=b)
