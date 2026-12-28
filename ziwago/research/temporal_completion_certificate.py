"""Research-only conservative binary spike completion certificate.

For each neuron/window, optimize the count/first-latency pair jointly over
all possible future binary events. Sum independent pairwise lower bounds
and subtract an IEEE float32 dot-product roundoff allowance. No calibrated
accuracy promise; only strict final raw linear score ordering.
"""
from __future__ import annotations
import torch

def _validated(prefix,total,w):
    if (type(total) is not int or total<2 or prefix.ndim!=2 or len(prefix)>total or
        len(prefix)<1 or prefix.device.type!="cpu" or w.device.type!="cpu" or
        w.dtype!=torch.float32 or w.ndim!=2 or w.shape[1]<2 or w.shape[0]!=4*prefix.shape[1]+1 or
        not bool(((prefix==0)|(prefix==1)).all()) or not bool(torch.isfinite(w).all()) or
        torch.get_float32_matmul_precision()!="highest"):
        raise ValueError("invalid binary native prefix or linear readout")
    magnitude=w.double().abs();tiny=torch.finfo(torch.float32).tiny
    if bool(((magnitude>0)&(magnitude<tiny)).any()) or float(magnitude.sum(0).max())>torch.finfo(torch.float32).max/2:
        raise ValueError("outside supported float32 product range")

def _window_lower(s,n,a,b,tau,*,gap=1,previous_last=None,suffix=None,vectorized=False):
    # a,b shape [neurons,rivals]. Native features are FP32, not exact reals:
    # construct the exact native representable per-count and latency values.
    m=len(s);count=s.sum(0).long();present=count>0
    known=s.bool().long().argmax(0) if m else torch.zeros(a.shape[0],dtype=torch.long)
    lat=torch.exp(-known.float()/tau).double()
    # Existing first spike fixes latency. Future count endpoints suffice.
    last=torch.where(s.bool(),torch.arange(m)[:,None],-100000).max(0).values if m else torch.full((len(count),),-100000,dtype=torch.long)
    if previous_last is not None:last=torch.maximum(last,previous_last)
    earliest=torch.maximum(torch.full_like(last,m),last+gap)
    remaining=((n-1-earliest)//gap+1).clamp(min=0)
    ca=(count.float()/n).double();cb=((count+remaining).float()/n).double()
    observed=torch.minimum(ca[:,None]*a,cb[:,None]*a)+lat[:,None]*b
    # If unseen, zero future spikes is feasible. For every possible first
    # future time j, optimize future count in [1,n-j].
    unknown=torch.zeros_like(a)
    if suffix is not None:
        unknown=suffix[earliest.clamp(0,n),torch.arange(len(count))]
        return torch.where(present[:,None],observed,unknown).sum(0)
    if vectorized:
        ix=(~present & (earliest<n)).nonzero().flatten()
        if len(ix):
            j=torch.arange(int(earliest[ix].min()),n)
            c0=(torch.ones(len(j),dtype=torch.float32)/n).double();c1=((1+(n-1-j)//gap).float()/n).double()
            l=torch.exp(-j.float()/tau).double()
            aa=a[ix];bb=b[ix]
            values=torch.minimum(c0[:,None,None]*aa,c1[:,None,None]*aa)+l[:,None,None]*bb
            values=torch.where(j[:,None,None]>=earliest[ix][None,:,None],values,torch.inf)
            unknown[ix]=values.min(0).values.clamp(max=0.)
        return torch.where(present[:,None],observed,unknown).sum(0)
    for j in range(m,n):
        c0=float(torch.tensor(1.,dtype=torch.float32)/n)
        c1=float(torch.tensor(float(1+(n-1-j)//gap),dtype=torch.float32)/n)
        l=float(torch.exp(torch.tensor(-float(j)/tau,dtype=torch.float32)))
        candidate=torch.minimum(c0*a,c1*a)+l*b
        unknown=torch.where((earliest<=j)[:,None],torch.minimum(unknown,candidate),unknown)
    return torch.where(present[:,None],observed,unknown).sum(0)

@torch.no_grad()
def certify(prefix,total,w,tau=20.,*,minimum_gap=1,_cache=None,vectorized=False):
    _validated(prefix,total,w)
    if tau!=20.:raise ValueError("bound tied to native latency decoder tau=20")
    if type(minimum_gap) is not int or minimum_gap<1:raise ValueError("invalid refractory lower gap")
    for k in range(1,minimum_gap):
        if len(prefix)>k and bool((prefix[k:].bool()&prefix[:-k].bool()).any()):raise ValueError("observed spikes violate claimed refractory gap")
    from .native_count_latency_archive import native_count_latency,decode_latency
    d=prefix.shape[1];half=total//2
    padded=torch.zeros(total,d,dtype=torch.float32);padded[:len(prefix)]=prefix
    c0,l0=native_count_latency(padded[:half]);c1,l1=native_count_latency(padded[half:])
    f=torch.cat((c0,c1,decode_latency(l0,half),decode_latency(l1,total-half),torch.ones(1)))
    raw=f@w;winner=int(raw.argmax());wd=w.double();a=wd[:,winner,None]-wd
    suffix0=suffix1=None
    if _cache is not None:
        suffix0,suffix1=_cache._suffix(winner,a)
    l=_window_lower(prefix[:half],half,a[:d],a[2*d:3*d],tau,gap=minimum_gap,suffix=suffix0,vectorized=vectorized)
    prior=prefix[:half];last=torch.where(prior.bool(),torch.arange(len(prior))[:,None],-100000).max(0).values-half
    l+=_window_lower(prefix[half:],total-half,a[d:2*d],a[3*d:4*d],tau,gap=minimum_gap,previous_last=last,suffix=suffix1,vectorized=vectorized)
    l+=a[-1]
    # All features in [0,1]. Conservative sequential multiplication and
    # reduction error bound (also covers fused products, not TF32).
    u=2.**-24;k=2*w.shape[0]+4
    if k*u>=1:raise ValueError("roundoff bound vacuous")
    err=(k*u/(1-k*u))*(wd.abs().sum(0)+wd[:,winner].abs().sum())
    # Double bound accumulation roundoff plus FP32 exp rounding. The native
    # latency exp may differ by a few ULP between vector/scalar kernels.
    err+=2.**-20*(wd[2*d:4*d].abs().sum(0)+wd[2*d:4*d,winner].abs().sum())
    err+=1e-12*(1+wd.abs().sum(0)+wd[:,winner].abs().sum())+4*k*torch.finfo(torch.float32).tiny
    l=l-err;l[winner]=torch.inf;minimum=float(l.min())
    return dict(winner=winner,certified=minimum>0,minimum_margin=minimum)


class CachedCompletionCertificate:
    """Lazy immutable per-winner suffix minima, reusable across source events."""
    def __init__(self,w,total,minimum_gap):
        if (type(total) is not int or total<2 or type(minimum_gap) is not int or minimum_gap<1
            or w.ndim!=2 or (w.shape[0]-1)%4!=0 or w.shape[1]<2):raise ValueError("invalid fixed completion geometry")
        self._w=w.detach().clone();self.total=total;self.gap=minimum_gap;self._tables={}
        _validated(torch.zeros(1,(w.shape[0]-1)//4),total,self._w)
    def _suffix(self,winner,coeff):
        if winner not in self._tables:
            d=(self._w.shape[0]-1)//4;half=self.total//2;tables=[]
            for n,a,b in ((half,coeff[:d],coeff[2*d:3*d]),(self.total-half,coeff[d:2*d],coeff[3*d:4*d])):
                j=torch.arange(n);c0=(torch.ones(n,dtype=torch.float32)/n).double();c1=((1+(n-1-j)//self.gap).float()/n).double()
                l=torch.exp(-j.float()/20.).double()
                values=torch.minimum(c0[:,None,None]*a,c1[:,None,None]*a)+l[:,None,None]*b
                v=torch.cat((values,torch.zeros_like(values[:1])),0)
                table=torch.flip(torch.cummin(torch.flip(v,(0,)),dim=0).values,(0,))
                tables.append(table)
            self._tables[winner]=tuple(tables)
        return self._tables[winner]
    def __call__(self,prefix):
        return certify(prefix,self.total,self._w,minimum_gap=self.gap,_cache=self)
    def tensor_bytes(self):
        return self._w.numel()*self._w.element_size()+sum(t.numel()*t.element_size() for q in self._tables.values() for t in q)
