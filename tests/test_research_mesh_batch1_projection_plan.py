import torch
from ziwago.cortex.moe_cortex import _project_zonal_events
from ziwago.research.mesh_batch1_projection_plan import MeshProjectionPlan
def test_bound_mesh_plan_exact_and_stale_fallback():
    g=torch.Generator().manual_seed(7);z,p,k=4,128,4;x=torch.randn(z,1,p,generator=g);x[x.abs()>.05]=0;t=torch.randint(0,p,(z,p,k),generator=g);w=torch.rand(z,p,k,generator=g)
    a=MeshProjectionPlan(t,w,k);v,ok=a.project(x,t,w,k,_project_zonal_events);assert ok and torch.equal(v.view(torch.int32),_project_zonal_events(x,t,w,k).view(torch.int32))
    w[0,0,0]=.2;v,ok=a.project(x,t,w,k,_project_zonal_events);assert not ok and torch.equal(v,_project_zonal_events(x,t,w,k))
