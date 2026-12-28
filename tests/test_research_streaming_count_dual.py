import torch
from ziwago.research.exact_count_replay import ExactCountReplay
from ziwago.research.streaming_count_dual import fit_count_dual
from ziwago.research.streaming_count_ridge import fit_count_stream
def test_dual_matches_primal_and_smaller_gram_when_few_rows():
    g=torch.Generator().manual_seed(7);x=torch.randint(0,8,(21,64),generator=g).float()/60.;y=torch.nn.functional.one_hot(torch.arange(21)%4,4).float()
    a=ExactCountReplay(x[:11],60);p,r=fit_count_stream(a,y[:11],x[11:],y[11:],5);d,s=fit_count_dual(a,y[:11],x[11:],y[11:],5)
    assert torch.allclose(p,d,atol=1e-7,rtol=0.) and s["dual_gram_rhs_bytes"]<r["normal_equation_bytes"]
