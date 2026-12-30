"""Block-local Q^T D Q after base MAP, explicit native local adjoint."""
import math
import torch
from native_balanced_identity_map import NativeBalancedIdentityMAP
from native_identity_map import identity_mask
from native_flat_scope import require,t_sha
from block_orthogonal import BLOCKS,BlockOrthogonal

def torch_fwht(x):
    y=x.contiguous();n=y.shape[-1];h=1
    while h<n:
        z=y.reshape(*y.shape[:-1],-1,2,h);a=z[...,0,:];b=z[...,1,:]
        y=torch.stack((a+b,a-b),dim=-2).reshape(*y.shape[:-1],n);h*=2
    return y/math.sqrt(n)

class NativeRotatedIdentityMAP(NativeBalancedIdentityMAP):
    def __init__(self,core,bridge,new_identity,sign,basis_seed=10901,identity_override=None):
        super().__init__(core,bridge,new_identity,sign,identity_override)
        self.basis_seed=basis_seed;self.basis_sign=torch.tensor(BlockOrthogonal(basis_seed).sign,dtype=torch.float32)
        self.basis_sha=t_sha(self.basis_sign)
    def _check_parameters(self):
        super()._check_parameters();require(t_sha(self.basis_sign)==self.basis_sha,'frozen orthogonal basis')
    def _mask(self,vector,role,context,operation,applied,dim):
        return identity_mask(dim,role,context,operation,applied,'context_only').to(vector)
    def _O(self,x):
        q=self.basis_sign.to(x);m=self.sign.to(x)
        return torch.cat([torch_fwht(torch_fwht(x[...,a:b]*q[a:b])*m[a:b])*q[a:b]for a,b in BLOCKS],dim=-1)
    def _transform(self,vector,mask,proof,transpose=False):
        if mask is None:return vector
        _,p,_,_=proof;identity=p.cue.identity
        applied=self.identity_override.get(identity,identity)if self.identity_override is not None else identity
        if applied!=self.new_identity:return vector*mask
        return self._O(vector)*mask if transpose else self._O(vector*mask)
