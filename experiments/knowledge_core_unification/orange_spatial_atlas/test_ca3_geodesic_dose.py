import numpy as np
import torch
import pytest
from experiments.knowledge_core_unification.orange_spatial_atlas.benchmark_ca3_geodesic_dose import geodesic
def test_equal_norm_angle_and_degenerate_refusal():
    q=torch.zeros(64);q[0]=1;p=np.zeros(64);p[1]=1
    for a in (0.,.25,.55,.95):
        z,actual=geodesic(q,p,a);assert abs(actual-a)<1e-5 and abs(float(z.norm())-1)<1e-6
    with pytest.raises(ValueError):geodesic(q,q.numpy(),.25)
