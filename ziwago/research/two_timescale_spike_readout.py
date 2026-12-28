"""Research-only native raster two-timescale endpoint readout.
Normalized causal exponential sums over two disjoint physical windows.
"""
import math
import torch
@torch.no_grad()
def temporal_features(spikes,tau_fast,tau_slow):
    if spikes.ndim!=2 or len(spikes)<2 or len(spikes)%2 or not torch.is_floating_point(spikes) or not bool(((spikes==0)|(spikes==1)).all()) or not math.isfinite(tau_fast) or not math.isfinite(tau_slow) or not 0<tau_fast<tau_slow:raise ValueError("invalid native temporal stream")
    out=[];max_error=0.;n=len(spikes)//2
    for s in (spikes[:n],spikes[n:]):
        idx=s.nonzero(); 
        for tau in (tau_fast,tau_slow):
            rho=math.exp(-1./tau);coeff=torch.exp(-torch.arange(n-1,-1,-1,dtype=torch.float64)/tau);norm=coeff.sum()
            z=torch.zeros(s.shape[1],dtype=torch.float64)
            if len(idx):z.scatter_add_(0,idx[:,1],coeff[idx[:,0]])
            z/=norm
            ref=torch.zeros_like(z)
            for row in s:ref=rho*ref+row.double()
            ref/=norm
            max_error=max(max_error,float((z-ref).abs().max()));out.append(z.float())
    return torch.cat(out),max_error
