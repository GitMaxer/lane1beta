import math
import pytest
import torch

from ziwago.cognition.language.legal_sequence_objective import legal_sequence_nll


def case(dtype=torch.float64):
    x=torch.randn(4,5,dtype=dtype,requires_grad=True)
    w=torch.randn(5,6,dtype=dtype,requires_grad=True)
    args=dict(prefixes=((),(1,),(1,2),(3,)),answers=((1,),(1,2),(3,)),eos_column=0,
              eventful=torch.ones(4,dtype=torch.bool),anchor_sha256="a"*64,
              protocol_sha256="b"*64,declared_complete=True)
    return x,w,args


@pytest.mark.parametrize("chunk",[1,2,6,20])
@pytest.mark.parametrize("dtype",[torch.float32,torch.float64])
def test_legal_trie_matches_dense_complete_path_loss_and_gradients(chunk,dtype):
    torch.manual_seed(42)
    x,w,args=case(dtype)
    logits=x@w;lp=logits.log_softmax(-1)
    branch=torch.stack([lp[0,1]+lp[1,0],lp[0,1]+lp[1,2]+lp[2,0],lp[0,3]+lp[3,0]])
    expected=-torch.logsumexp(branch,dim=0)
    gx,gw=torch.autograd.grad(expected,(x,w))
    result=legal_sequence_nll(x,w,chunk=chunk,**args)
    ix,iw=torch.autograd.grad(result,(x,w))
    tol=1e-10 if dtype==torch.float64 else 2e-6
    torch.testing.assert_close(result,expected,rtol=tol,atol=tol)
    torch.testing.assert_close(ix,gx,rtol=tol,atol=tol)
    torch.testing.assert_close(iw,gw,rtol=tol,atol=tol)


def test_common_offset_uniform_legal_mass_and_prefix_shared_eos():
    x=torch.ones(4,1,dtype=torch.float64,requires_grad=True)
    w=torch.full((1,6),1e200,dtype=torch.float64,requires_grad=True)
    _,_,args=case()
    result=legal_sequence_nll(x,w,chunk=2,**args)
    assert float(result.detach())==pytest.approx(-math.log(2/36+1/216))
    result.backward()
    assert torch.isfinite(w.grad).all()


@pytest.mark.parametrize("failure",["duplicate","missing","extra","silent","eos","unknown"])
def test_illegal_set_capture_fails_closed(failure):
    x,w,args=case()
    if failure=="duplicate":args["answers"]+=((1,),)
    if failure=="missing":args["prefixes"]=args["prefixes"][:-1];x=x[:-1];args["eventful"]=args["eventful"][:-1]
    if failure=="extra":args["prefixes"]=args["prefixes"]+((4,),);x=torch.cat([x,x[:1]]);args["eventful"]=torch.ones(5,dtype=torch.bool)
    if failure=="silent":args["eventful"][1]=False
    if failure=="eos":args["answers"]=((1,0),)
    if failure=="unknown":args["declared_complete"]=False
    with pytest.raises(ValueError):legal_sequence_nll(x,w,**args)
