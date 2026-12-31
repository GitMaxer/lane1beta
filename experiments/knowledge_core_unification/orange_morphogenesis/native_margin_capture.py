"""M327 passive native hard-comparator margin capture; no changed output.
The ordinary USNeuronPool.step returns its pre-reset voltage and effective
threshold; record the exact available output and pre-tick refractory mask.
Down-phase is recorded separately (pre-reset voltage may already be clamped).
Only explicit research-owner instances, context restores original method.
"""
from contextlib import contextmanager
import torch

@contextmanager
def capture_margins(pools):
    from ziwago.core.neuron import USNeuronPool
    wanted={id(p):p for p in pools};records={};original=USNeuronPool.step
    def step(self,*args,**kw):
        if id(self) not in wanted:return original(self,*args,**kw)
        before=self.refr.detach().clone();out=original(self,*args,**kw);v=out.v_s_pre_reset.detach().clone();th=out.theta_eff.detach().clone();down=getattr(self,'down_phase_mask',None) if bool(getattr(self,'enable_elif_metabolic_gate',False)) else None;down=torch.zeros_like(out.s,dtype=torch.bool) if down is None else down.detach().clone().bool();assert before.shape==v.shape==th.shape==out.s.shape==down.shape
        records[id(self)]=(v-th,before,down,out.s.detach().clone());return out
    USNeuronPool.step=step
    try:yield records
    finally:USNeuronPool.step=original
