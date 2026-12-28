import torch
from ziwago.config import USSynapseCfg
from ziwago.core.synapse import GenesisSynapse
from ziwago.research.cross_homeostatic import rate_changes,apply_native_magnitude
def test_reciprocal_rule_signs_and_zero_setpoint():
    d=rate_changes(.02,.03,.05,.06,1.,"cross")
    assert d["ee"]>0 and d["ei"]<0 and d["ie"]<0 and d["ii"]>0
    assert all(v==0 for v in rate_changes(.05,.06,.05,.06,1.,"cross").values())
def test_native_magnitude_bounds_mask_and_fast_unchanged():
    for sign in ("exc","inh"):
        s=GenesisSynapse(6,4,USSynapseCfg(density=.5,sign=sign),seed=3,init_scale=.2)
        old=s.w_slow.clone();fast=s.w_fast.clone();mask=s.mask.clone()
        apply_native_magnitude(s,.1)
        assert torch.equal(s.w_slow[~mask],old[~mask]) and torch.equal(fast,s.w_fast)
        assert (s.w_slow[mask].abs()>=old[mask].abs()).all()
