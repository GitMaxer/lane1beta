import torch
from ziwago.cortex.moe_cortex import _project_zonal_events
from ziwago.research.mesh_batch1_sparse import project_batch1
def test_actual_order_and_fallback_batch_one():
    g=torch.Generator().manual_seed(7);z,p,k=4,128,4;x=(torch.rand(z,1,p,generator=g)<.03).float();t=torch.randint(0,p,(z,p,k),generator=g);t[:,:,1]=t[:,:,0];w=torch.rand(z,p,k,generator=g);w[0,0,0]=2**20
    a,used=project_batch1(x,t,w,k,_project_zonal_events);assert used and torch.equal(a.view(torch.int32),_project_zonal_events(x,t,w,k).view(torch.int32))
    w[0,0,0]=-1.;a,used=project_batch1(x,t,w,k,_project_zonal_events);assert not used and torch.equal(a,_project_zonal_events(x,t,w,k))
