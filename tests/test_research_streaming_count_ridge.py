import torch
from ziwago.research.exact_count_replay import ExactCountReplay
from ziwago.research.streaming_count_ridge import fit_count_stream
def test_stream_normal_equations_match_dense_native_rate():
    g=torch.Generator().manual_seed(7);x=torch.randint(0,8,(27,32),generator=g).float()/60.;y=torch.nn.functional.one_hot(torch.arange(27)%4,4).float()
    a=ExactCountReplay(x[:16],60);w,r=fit_count_stream(a,y[:16],x[16:],y[16:],5)
    z=torch.cat((x,torch.ones(len(x),1)),1).double();ref=torch.linalg.solve(z.T@z+.1*torch.eye(33,dtype=torch.float64),z.T@y.double()).float()
    assert torch.allclose(w,ref,atol=1e-7,rtol=0.) and r["peak_design_chunk_bytes"]<z.numel()*8
