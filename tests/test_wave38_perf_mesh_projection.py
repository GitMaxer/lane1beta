"""Independent historical dense zonal projection, CPU exact sparse path."""
import copy
from unittest.mock import patch
import torch
import pytest
from ziwago.cortex import moe_cortex as mc
from ziwago.organism.trainer_handoff import data_sha256


def reference(spikes,targets,weights,k,**kwargs):
    z,b,p=spikes.shape
    source_events=spikes.clamp_min(0.0).unsqueeze(-1)*weights.unsqueeze(1)
    expanded_targets=targets.unsqueeze(1).expand(z,b,p,k)
    projected=torch.zeros(z,b,p,device=spikes.device)
    projected.scatter_add_(2,expanded_targets.reshape(z,b,-1),source_events.reshape(z,b,-1))
    return projected


def bits_equal(a,b):
    assert a.dtype==b.dtype and a.shape==b.shape
    assert torch.equal(a.contiguous().view(torch.uint8),b.contiguous().view(torch.uint8))


def fixture(batch=4,rate=.01,case='ordinary'):
    r=torch.Generator().manual_seed(7);z,p,k=16,1024,4
    x=torch.rand(z,batch,p,generator=r);x*=x<rate
    w=torch.rand(z,p,k,generator=r);t=torch.randint(0,p,(z,p,k),generator=r)
    if case=='duplicate': t[:,:,1]=t[:,:,0]
    elif case=='zero_sign': x.flatten()[::17]=-0.;w.flatten()[::13]=-0.
    elif case=='negative': w[0,0,0]=-1.
    elif case=='nonfinite': w.view(torch.int32)[0,0,0]=0x7FC00001
    elif case=='invalid_target':t[0,0,0]=p
    elif case=='strided':x=x.transpose(0,1).contiguous().transpose(0,1)
    elif case=='nonpositive':x[:,:,::2]=-x[:,:,::2]
    elif case=='overflow':
        x[0,0,0]=torch.finfo(torch.float32).max;w[0,0]=torch.finfo(torch.float32).max
    return x,t,w


@pytest.mark.parametrize('batch',[1,4,8])
@pytest.mark.parametrize('rate',[0.,.001,.01,.02,.1])
def test_exact_density_and_batch(batch,rate):
    x,t,w=fixture(batch,rate);bits_equal(reference(x,t,w,4),mc._project_zonal_events(x,t,w,4,allow_sparse=True))


@pytest.mark.parametrize('case',['duplicate','zero_sign','negative','nonfinite','invalid_target','strided','nonpositive','overflow'])
def test_edge_cases(case):
    x,t,w=fixture(4,.01,case)
    if case=='invalid_target':
        for f in (reference,mc._project_zonal_events):
            with pytest.raises(RuntimeError,match='out of bounds'):f(x,t,w,4,allow_sparse=True)
    else: bits_equal(reference(x,t,w,4),mc._project_zonal_events(x,t,w,4,allow_sparse=True))


def test_default_dtype_invalid_reference_behavior():
    x,t,w=fixture();old=torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.float64)
        for fn in (reference,mc._project_zonal_events):
            with pytest.raises(RuntimeError,match='dtype to be equal'):fn(x,t,w,4,allow_sparse=True)
    finally: torch.set_default_dtype(old)


def test_actual_mesh_integrate_state_and_versions():
    a=mc.CorticalSynapticMesh(16,1024,seed=12,connections_per_source=4,collect_telemetry=True)
    x,t,w=fixture(4,.01,'duplicate');a.zone_targets=t;a.zone_connection_weights=w
    b=copy.deepcopy(a);routing=torch.rand(16,generator=torch.Generator().manual_seed(19))
    for tick in range(1,9):
        x,_,_=fixture(4,.001*(tick+1),'zero_sign');x[x>0]=1.
        oa={k:v for k,v in vars(a).items() if isinstance(v,torch.Tensor)}
        ob={k:v for k,v in vars(b).items() if isinstance(v,torch.Tensor)}
        va={k:v._version for k,v in oa.items()};vb={k:v._version for k,v in ob.items()}
        ar=a.integrate(x,routing,None,tick,capture_eligibility=True,sparse_projection=True)
        with patch.object(mc,'_project_zonal_events', reference):
            br=b.integrate(x,routing,None,tick,capture_eligibility=True)
        for k,v in vars(ar).items():
            if isinstance(v,torch.Tensor):bits_equal(v,getattr(br,k))
            else:assert v==getattr(br,k)
        for k,v in vars(a).items():
            if isinstance(v,torch.Tensor):bits_equal(v,getattr(b,k))
            else:assert v==getattr(b,k)
        assert data_sha256(mc.export_runtime_tree(a))==data_sha256(mc.export_runtime_tree(b))
        for k,old_a in oa.items():
            new_a,new_b=getattr(a,k),getattr(b,k)
            assert (new_a is old_a)==(new_b is ob[k])
            if new_a is old_a: assert new_a._version-va[k]==new_b._version-vb[k]
            else: assert new_a._version==new_b._version


def test_sparse_dispatch_and_dense_rejection():
    with patch.object(torch,'nonzero',wraps=torch.nonzero) as observed:
        x,t,w=fixture(4,.01)
        bits_equal(reference(x,t,w,4),mc._project_zonal_events(x,t,w,4,allow_sparse=True))
        assert observed.call_count==1
        # Default remains dense even when sparse branch could qualify.
        bits_equal(reference(x,t,w,4),mc._project_zonal_events(x,t,w,4))
        assert observed.call_count==1
        x,t,w=fixture(1,.01)
        bits_equal(reference(x,t,w,4),mc._project_zonal_events(x,t,w,4,allow_sparse=True))
        x,t,w=fixture(4,.1)
        bits_equal(reference(x,t,w,4),mc._project_zonal_events(x,t,w,4,allow_sparse=True))
        assert observed.call_count==1


def test_duplicate_order_high_dynamic_range_across_threads():
    orig=torch.get_num_threads()
    try:
        x,t,w=fixture(8,.01,'duplicate');x[x>0]=1.;t.zero_()
        w[:,:,0]=2**20;w[:,:,1]=.003;w[:,:,2]=1.;w[:,:,3]=2**-10
        for th in (1,2,4):
            torch.set_num_threads(th)
            bits_equal(reference(x,t,w,4),mc._project_zonal_events(x,t,w,4,allow_sparse=True))
    finally: torch.set_num_threads(orig)
