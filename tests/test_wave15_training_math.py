import torch
import pytest
from ziwago.cognition.language.trace_role_geometry import raw_scaled_metrics,projector_tangent_step


@pytest.mark.parametrize('chunk',[1,6,17])
def test_rank_cache_exact_budget_ties_silence(chunk):
    g=torch.Generator().manual_seed(7)
    w=torch.randn(8,17,generator=g);w[:,6]=w[:,0]
    x=torch.randn(5,8,generator=g);y=torch.tensor([6,0,9,16,-1])
    valid=torch.tensor([True,True,True,True,False]);events=torch.tensor([True,True,False,True,False])
    opts=dict(valid=valid,eventful=events,scale=8.,chunk=chunk)
    r=raw_scaled_metrics(x,w,y,rank_cache_bytes=0,**opts)
    for cap in (4*17*4-1,4*17*4,64*1024*1024):
        assert raw_scaled_metrics(x,w,y,rank_cache_bytes=cap,**opts)==r
    with pytest.raises(ValueError):raw_scaled_metrics(x,w,y,rank_cache_bytes=-1,**opts)


@pytest.mark.parametrize('dtype',[torch.float32,torch.float64])
@pytest.mark.parametrize('zero',[False,True])
@pytest.mark.parametrize('noncontig',[False,True])
@pytest.mark.parametrize('mode',['none','all','partial','empty'])
def test_tangent_dense_matches_advanced_indexing(dtype,zero,noncontig,mode):
    g=torch.Generator().manual_seed(13)
    w=torch.nn.functional.normalize(torch.randn(7,19,generator=g,dtype=dtype),dim=0)
    grad=torch.randn(7,19,generator=g,dtype=dtype)
    if zero:w[:,0]=0
    if noncontig:w=w.T.contiguous().T;grad=grad.T.contiguous().T
    m=torch.ones(19,dtype=torch.bool)
    if mode=='partial':m[::2]=False
    if mode=='empty':m[:]=False
    orig=w.clone();before=grad.clone();norm=w.norm(dim=0);active=m&(norm>0)
    expected=w.clone()
    if active.any():
        u=w[:,active]/norm[active];gg=grad[:,active];t=gg-u*(u*gg).sum(0)
        step=u-.03*t;expected[:,active]=step/step.norm(dim=0)
    got=projector_tangent_step(w,grad,learning_rate=.03,mutable=None if mode=='none' else m)
    assert torch.equal(expected,got) and torch.equal(orig,w) and torch.equal(before,grad)
    assert w.data_ptr()!=got.data_ptr() and got.stride()==expected.stride()


def test_eos_rank_cache_preserves_original_eos_column():
    from ziwago.cognition.language.eos_objective import eos_metrics,CONTINUE,STOP,UNKNOWN
    x=torch.eye(4);w=torch.zeros(4,17);w[0,6]=.1;w[0,7]=.1;w[1,2]=.2;w[1,6]=.2
    y=torch.tensor([7,6,9,2]);cl=torch.tensor([CONTINUE,STOP,UNKNOWN,CONTINUE]);event=torch.tensor([True,True,True,False])
    opts=dict(eos_column=6,chunk=5)
    off=eos_metrics(x,w,y,cl,event,rank_cache_bytes=0,**opts)
    for cap in (3*17*4-1,3*17*4,64*1024*1024):
        assert eos_metrics(x,w,y,cl,event,rank_cache_bytes=cap,**opts)==off
