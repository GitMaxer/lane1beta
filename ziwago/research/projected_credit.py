"""V23 train-only spatially compressed temporal eligibility shadow.

Per-contact increments are observed by native owner, never synthesized by
this class. Project presynaptic dimension into an orthonormal shared
basis; reapply live native contact mask to reconstructed candidates.
No native weight, trace, owner or physiology mutation.
"""
from __future__ import annotations
import math
import torch


def fit_presynaptic_basis(increments, rank):
    """Uncentered PCA of measured signed training contact increments."""
    if type(increments) not in (tuple,list) or not increments:
        raise ValueError("training increments required")
    if not isinstance(increments[0],torch.Tensor) or increments[0].ndim!=2:
        raise ValueError("actual contact matrices required")
    n=increments[0].shape[1]
    if type(rank) is not int or not 1<=rank<=n<=256:
        raise ValueError("invalid bounded basis rank")
    if any(not isinstance(x,torch.Tensor) or x.ndim!=2 or x.shape[1]!=n
           or x.device.type!="cpu" or not x.is_floating_point()
           or not torch.isfinite(x).all() for x in increments):
        raise ValueError("finite shared presynaptic geometry required")
    gram=sum((x.double().T@x.double() for x in increments),
             torch.zeros(n,n,dtype=torch.float64))
    if not torch.isfinite(gram).all() or float(gram.trace())<=0:
        raise ValueError("nonfinite or empty training covariance")
    values,vectors=torch.linalg.eigh(gram)
    basis=vectors[:,-rank:].flip(1)
    # Canonicalize sign by largest absolute coefficient. Near tie
    # eigenspace ambiguity remains a limitation, not semantic identity.
    for i in range(rank):
        pivot=torch.argmax(basis[:,i].abs())
        if basis[pivot,i]<0:basis[:,i].neg_()
    return basis.float().contiguous(), values.flip(0).clamp_min(0)


def dct_basis(n,rank):
    if type(rank) is not int or type(n) is not int or not 1<=rank<=n<=256:
        raise ValueError("invalid bounded DCT rank")
    i=torch.arange(n,dtype=torch.float64)+.5
    k=torch.arange(rank,dtype=torch.float64)
    basis=torch.cos(math.pi/n*i[:,None]*k[None,:])*math.sqrt(2/n)
    basis[:,0]/=math.sqrt(2)
    return basis.float()


class ProjectedCreditBank:
    """Five FP32 temporal states in rank-r shared presynaptic coordinates."""
    def __init__(self,basis,n_post,*,mode="cascade",implicit_identity=False):
        if (not isinstance(basis,torch.Tensor) or basis.ndim!=2
                or basis.dtype!=torch.float32 or basis.device.type!="cpu"
                or not torch.isfinite(basis).all() or not 1<=basis.shape[1]<=basis.shape[0]<=256
                or type(implicit_identity) is not bool or type(n_post) is not int or not 1<=n_post<=256 or mode not in ("cascade","parallel")):
            raise ValueError("bounded finite CPU projection required")
        gram=basis.T@basis
        if not torch.allclose(gram,torch.eye(basis.shape[1]),atol=2e-6,rtol=2e-6):
            raise ValueError("orthonormal projection required")
        if implicit_identity and (basis.shape[0]!=basis.shape[1] or not torch.equal(basis,torch.eye(basis.shape[0]))):
            raise ValueError("implicit basis must be exact identity")
        self.n_pre=basis.shape[0]
        self.basis=None if implicit_identity else basis.detach().clone()
        self.mode=mode;self.tick=0
        self.state=torch.zeros(5,n_post,basis.shape[1],dtype=torch.float32)

    @torch.no_grad()
    def update(self,tick,increment=None):
        if type(tick) is not int or not self.tick<tick<=100000:
            raise ValueError("monotone bounded local tick required")
        if increment is not None and (not isinstance(increment,torch.Tensor)
                or increment.shape!=(self.state.shape[1],self.n_pre)
                or not increment.is_floating_point() or increment.device.type!="cpu"
                or not torch.isfinite(increment).all()):
            raise ValueError("finite observed physical contact impulse required")
        dt=tick-self.tick
        if self.mode=="cascade":
            x=dt/16.
            coeff=[math.exp(-x+k*math.log(x)-math.lgamma(k+1)) for k in range(5)]
            new=torch.zeros_like(self.state)
            for i in range(5):
                for j in range(i+1):
                    new[i].add_(self.state[j],alpha=coeff[i-j])
        else:
            decay=torch.tensor([math.exp(-dt/tau) for tau in (4.,12.,32.,96.,256.)],dtype=torch.float32)
            new=self.state*decay[:,None,None]
        if increment is not None:
            code=increment.float() if self.basis is None else increment.float()@self.basis
            if self.mode=="cascade":new[0]+=code
            else:new+=code[None]
        if not torch.isfinite(new).all():raise ValueError("projected trace overflow")
        self.state=new;self.tick=tick

    @torch.no_grad()
    def decode_channels(self,mask):
        if (not isinstance(mask,torch.Tensor) or mask.dtype!=torch.bool
                or mask.device.type!="cpu" or mask.shape!=(self.state.shape[1],self.n_pre)):
            raise ValueError("actual native contact mask required")
        # Full decoded channels are transient diagnostic data only.
        out=(self.state if self.basis is None else self.state@self.basis.T)*mask
        if not torch.isfinite(out).all():raise ValueError("projected decode overflow")
        return out

    def bytes(self):
        return dict(dynamic=self.state.numel()*4,basis=0 if self.basis is None else self.basis.numel()*4)
