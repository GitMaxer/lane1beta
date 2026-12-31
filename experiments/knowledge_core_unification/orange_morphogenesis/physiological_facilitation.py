"""M301 detached branch-local transient conductance research.
Only real successive local membrane voltages enter the trace; no field,
source id, target token, labels or future state. Base weights are immutable.
A temporary stock-input conductance matrix is computed before a read tick,
Frobenius-normalized to the original stock bank, then caller restores the
base tensor. This is a physiological intervention, not a production class.
"""
import math
import torch

class BranchTrace:
    def __init__(self,tree,*,tau=64.,gain=.5):
        if not math.isfinite(tau) or not 1<=tau<=256 or not math.isfinite(gain) or not 0<=gain<=.5:raise ValueError('bounded trace')
        self._owner=tree;self._tau=float(tau);self._gain=float(gain);self.state=torch.zeros(tree.k,dtype=tree.w_syn.dtype,device=tree.w_syn.device)
    def reset(self):self.state.zero_()
    def observe(self,tree,before,after,*,dt=1.):
        if tree is not self._owner or not math.isfinite(dt) or dt<=0 or before.shape!=after.shape or before.shape[-1]!=tree.k or not bool(torch.isfinite(before).all() and torch.isfinite(after).all()):raise ValueError('invalid physical trace event')
        d=(after.detach()-before.detach()).reshape(-1,tree.k).mean(0)/60.;self.state=(self.state*math.exp(-dt/self._tau)+d).clamp(-.5,.5)
    def conductance(self,tree,*,permutation=None):
        if tree is not self._owner or tree.native_d<=0:raise ValueError('foreign trace')
        if permutation is not None and (not isinstance(permutation,torch.Tensor) or permutation.dtype!=torch.long or permutation.ndim!=1 or tuple(sorted(permutation.tolist()))!=tuple(range(tree.k))):raise ValueError('not a permutation')
        t=self.state if permutation is None else self.state[permutation]
        base=tree.w_syn;stock=base[:,:tree.native_d];factor=1.+self._gain*torch.tanh(t*4.);new=stock*factor[:,None];norm=torch.linalg.vector_norm(stock);newnorm=torch.linalg.vector_norm(new)
        if float(newnorm)==0:return base
        new=new*(norm/newnorm);return torch.cat((new,base[:,tree.native_d:]),dim=1)
