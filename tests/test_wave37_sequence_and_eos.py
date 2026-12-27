import pytest
import torch

from ziwago.cognition.language.legal_sequence_objective import legal_sequence_nll
from ziwago.cognition.language.eos_objective import eos_rank_margin,CONTINUE,STOP


@pytest.mark.parametrize("dtype,offset",[(torch.float32,1e20),(torch.float64,1e200)])
@pytest.mark.parametrize("chunk",[1,2,4,8])
def test_equal_tiny_legal_paths_keep_normalized_responsibility(dtype,offset,chunk):
    x=torch.tensor([[1.,0.],[0.,1.],[0.,1.]],dtype=dtype,requires_grad=True)
    w=torch.tensor([[offset,0.,0.,0.],[0.,0.,0.,0.]],dtype=dtype,requires_grad=True)
    result=legal_sequence_nll(x,w,prefixes=((),(1,),(2,)),answers=((1,),(2,)),
        eos_column=0,eventful=torch.ones(3,dtype=torch.bool),anchor_sha256='a'*64,
        protocol_sha256='b'*64,declared_complete=True,chunk=chunk)
    assert float(result.detach())==pytest.approx(offset)
    result.backward()
    # Both legal first columns have responsibility 1/2, not 1.
    expected=torch.tensor([[1.,-.5,-.5,0.],[-.75,.25,.25,.25]],dtype=dtype)
    torch.testing.assert_close(w.grad,expected)


@pytest.mark.parametrize("dtype,offset",[(torch.float32,1e20),(torch.float64,1e200)])
@pytest.mark.parametrize("target,cls,gradient",[(1,CONTINUE,[1.,-1.,0.]),(0,STOP,[-1.,1.,0.])])
@pytest.mark.parametrize("chunk",[1,2,4])
def test_eos_hinge_margin_survives_equal_common_offset(dtype,offset,target,cls,gradient,chunk):
    x=torch.ones(1,1,dtype=dtype,requires_grad=True)
    w=torch.full((1,3),offset,dtype=dtype,requires_grad=True)
    result=eos_rank_margin(x,w,torch.tensor([target]),torch.tensor([cls]),torch.tensor([True]),
        eos_column=0,continue_weight=1.,stop_weight=1.,margin=.25,chunk=chunk)
    assert float(result.detach())==pytest.approx(.25)
    result.backward()
    torch.testing.assert_close(w.grad,torch.tensor([gradient],dtype=dtype))


@pytest.mark.parametrize("target,cls",[(1,CONTINUE),(0,STOP)])
def test_eos_margin_unrepresentable_difference_fails_closed(target,cls):
    x=torch.ones(1,1,dtype=torch.float64)
    huge=torch.finfo(torch.float64).max
    w=torch.tensor([[huge,-huge]],dtype=torch.float64)
    with pytest.raises(ValueError,match="unrepresentable"):
        eos_rank_margin(x,w,torch.tensor([target]),torch.tensor([cls]),torch.tensor([True]),
            eos_column=0,continue_weight=1.,stop_weight=1.,margin=.25,chunk=1)


def test_rare_shared_prefix_does_not_erase_suffix_branch_responsibility():
    # Root rare token 1 has log probability approx -1e20. Then legal 2,3
    # differ by log(3), and both terminal EOS probabilities are equal.
    x=torch.tensor([[1.,0.,0.],[0.,1.,0.],[0.,0.,1.],[0.,0.,1.]],requires_grad=True)
    w=torch.tensor([[1e20,0.,0.,0.],[0.,0.,0.,1.0986122886681098],[0.,0.,0.,0.]],requires_grad=True)
    loss=legal_sequence_nll(x,w,prefixes=((),(1,),(1,2),(1,3)),answers=((1,2),(1,3)),
        eos_column=0,eventful=torch.ones(4,dtype=torch.bool),anchor_sha256='a'*64,
        protocol_sha256='b'*64,declared_complete=True,chunk=2)
    loss.backward()
    # Row (1,) distribution [1/6,1/6,1/6,1/2] and legal
    # posterior [0,0,1/4,3/4]. A flattened path sum invents 1/2 ties.
    torch.testing.assert_close(w.grad[1],torch.tensor([1/6,1/6,-1/12,-.25]))


def test_equal_rare_distinct_outgoing_edges_preserve_suffix_likelihood():
    x=torch.eye(3,requires_grad=True)
    w=torch.tensor([[1e20,0.,0.,0.],[0.,0.,0.,0.],[1.0986122886681098,0.,0.,0.]],requires_grad=True)
    loss=legal_sequence_nll(x,w,prefixes=((),(1,),(2,)),answers=((1,),(2,)),
        eos_column=0,eventful=torch.ones(3,dtype=torch.bool),anchor_sha256='a'*64,
        protocol_sha256='b'*64,declared_complete=True,chunk=1)
    loss.backward()
    # Suffix EOS probabilities are 1/4 and 1/2 -> posterior 1/3, 2/3.
    torch.testing.assert_close(w.grad[0],torch.tensor([1.,-1/3,-2/3,0.]))
