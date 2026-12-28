import torch
import pytest
from ziwago.research.exact_count_replay import ExactCountReplay
from ziwago.research.count_bitset_gram import gram,fit_bitset_dual
from ziwago.research.streaming_count_ridge import fit_count_stream
def test_native_count_bitset_gram_exact_up_to_fp64_rounding():
    g=torch.Generator().manual_seed(7);x=torch.randint(0,7,(21,64),generator=g).float()/60.;y=torch.nn.functional.one_hot(torch.arange(21)%4,4).float()
    a=ExactCountReplay(x[:11],60);b=ExactCountReplay(x[11:],60)
    k,_=gram(a,b);z=x.double()
    assert torch.allclose(k,z[:11]@z[11:].T+1,atol=2e-14,rtol=0.)
    sliced,_=gram(a,b,pair_budget_bytes=64);assert torch.equal(k,sliced)
    with pytest.raises(ValueError):gram(a,b,pair_budget_bytes=1)
    with pytest.raises(ValueError):gram(a,b,gram_budget_bytes=10)
    with pytest.raises(ValueError):gram(a,b,mask_budget_bytes=2)
    w,_=fit_bitset_dual(a,b,y[:11],y[11:],5);ref,_=fit_count_stream(a,y[:11],x[11:],y[11:],5)
    assert torch.allclose(w,ref,atol=1e-7,rtol=0.)
