import torch,json
from ziwago.memory.dual_hippocampus import MergedLaplaceBank,DualHippocampus
from ziwago.memory.laplace import LaplaceBank
from ziwago.config import HippocampusCfg
if __name__ == '__main__':
    for cls in (LaplaceBank,MergedLaplaceBank):
     for dtype in (torch.float16,torch.bfloat16,torch.float32,torch.float64):
      b=cls(2,num_scales=8);b.reset_state(1,dtype=dtype);maxv=torch.finfo(dtype).max
      v=torch.full_like(b.state,maxv*.6);v[3]=maxv*.75;b.state=v
      print(cls.__name__,dtype,'slow',float(b.slow_profile()[0,0]),'timecell_center',float(b.time_cells()[3,0,0]),'expect',maxv*.15)
      if cls is MergedLaplaceBank:print('mean',float(b.context_summary()[0,0]))
    d=DualHippocampus(HippocampusCfg(n_ec=32,n_dg=96,n_ca3=64),input_dim=32,seed=5);d.laplace.reset_state(1)
    # Restore a finite bank; ordinary zero current input keeps unrelated owners valid.
    maxv=torch.finfo(torch.float32).max;target=torch.full_like(d.laplace.state,maxv*.6);target[3]=maxv*.75;d.laplace.state=target/d.laplace.alphas
    x=torch.zeros(1,32);o=d.tick(x,.8,.1,learn=False)
    print('native tick',d.tick_n,'finite_state',torch.isfinite(d.laplace.state).all().item(),'slow',float(o.slow_profile[0,0]),'context',float(o.context_summary[0,0]),'timecell',float(o.time_cells[3,0,0]))
