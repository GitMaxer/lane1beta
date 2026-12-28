"""Current-main standalone BasalGanglia numerical admission, not Flat learning."""
import math

import pytest
import torch

from ziwago.action.basal_ganglia import BasalGanglia
from ziwago.config import BasalGangliaCfg
from ziwago.organism.trainer_handoff import data_sha256


def _owner(dtype=torch.float32, device="cpu"):
    b = BasalGanglia(BasalGangliaCfg(
        n_actions=3, a0=.05, k_stn=0., sigma_ddm=0., leak=0.,
        alpha_rl=.05), seed=17)
    b.w_go.zero_()
    b.w_nogo.zero_()
    b.w_go[0].fill_(1)
    ctx=torch.tensor([1.,.2,-.1],dtype=dtype,device=device)
    assert b.step(ctx,ox=0.,ado=0.,ht=0.).decided
    assert b._last_action==0
    return b,ctx


def _digest(b):
    return data_sha256({
        "weights":(b.w_go,b.w_nogo,b.w_v),
        "acc":b.acc,
        "eligibility":b.e_pre,
        "v_prev":b.v_prev,
        "context_dim":b._context_dim,
        "pending_ms":b._pending_ms,
        "action":b._last_action,
        "noise_seed":b._noise_seed,
        "noise_states":{k:g.get_state() for k,g in b._noise_streams.items()},
    })


def _same_object_ids(b):
    return tuple(id(t) for t in (b.w_go,b.w_nogo,b.w_v,b.acc,b.e_pre))


def _reference_reward(b,r,ctx_mean,da,ado):
    """Previous 5efa67e arithmetic and update ordering for valid inputs only."""
    ctx=b._prepare_context(ctx_mean).squeeze(0).detach()
    c=b.cfg
    v_now=float(ctx @ b.w_v) if ctx.numel() else 0.0
    delta=float(r)+c.gamma_td*v_now-b.v_prev
    b.v_prev=v_now
    decay=math.exp(-1.0/c.eligibility_tau_ms)
    b.e_pre=b.e_pre*decay+ctx
    d2=1.0-c.k_het*float(ado)
    act=torch.zeros(c.n_actions,device=ctx.device,dtype=ctx.dtype)
    act[b._last_action]=1.0
    outer=torch.outer(act,b.e_pre)
    b.w_go.add_(c.alpha_rl*delta*outer*float(da)).clamp_(
        min=c.weight_min,max=c.weight_max)
    b.w_nogo.add_(c.alpha_rl*(-delta)*outer*d2).clamp_(
        min=c.weight_min,max=c.weight_max)
    b.w_v.add_(c.alpha_rl*delta*ctx)
    b._last_action=None
    return float(delta)


@pytest.mark.parametrize("dtype",[torch.float32,torch.float64])
def test_valid_signed_rewards_are_byte_exact_to_prior_update(dtype):
    actual,ctx=_owner(dtype)
    reference,_=_owner(dtype)
    assert _digest(actual)==_digest(reference)
    for i,(r,da,ado) in enumerate(((.75,.8,.2),(-.25,.4,.1),(0.,.5,.3),(.2,0.,.0))):
        if i:
            a=actual.step(ctx,ox=0.,ado=0.,ht=0.)
            b=reference.step(ctx,ox=0.,ado=0.,ht=0.)
            assert a.decided==b.decided and a.decided
            assert torch.equal(a.action,b.action) and torch.equal(a.value,b.value)
        old_ids=_same_object_ids(actual)[:4]
        assert actual.reward(r,ctx,da,ado)==_reference_reward(reference,r,ctx,da,ado)
        assert _digest(actual)==_digest(reference)
        assert _same_object_ids(actual)[:4]==old_ids


def test_valid_reward_dtype_migration_preserves_prior_values():
    actual,ctx=_owner()
    reference,_=_owner()
    migrated=ctx.double()
    assert actual.reward(.5,migrated,.8,.1)==_reference_reward(reference,.5,migrated,.8,.1)
    assert _digest(actual)==_digest(reference)
    assert all(t.dtype==torch.float64 for t in
               (actual.w_go,actual.w_nogo,actual.w_v,actual.acc,actual.e_pre))


def test_finite_input_reward_overflow_is_transactional_and_action_still_consumable():
    b,ctx=_owner()
    old=_digest(b); ids=_same_object_ids(b)
    rng=torch.get_rng_state().clone()
    with pytest.raises(ValueError,match="derived reward tensor is nonfinite"):
        b.reward(1e308,ctx,1.,0.)
    assert _digest(b)==old and _same_object_ids(b)==ids
    assert b._last_action==0 and torch.equal(torch.get_rng_state(),rng)
    assert b.reward(.5,ctx,.8,.2)==pytest.approx(.5)
    assert b._last_action is None and torch.isfinite(b.w_v).all()


@pytest.mark.parametrize("case",["value_overflow","eligibility_overflow","dtype_migration_overflow"])
def test_other_finite_derived_overflow_leaves_full_owner_untouched(case):
    b,ctx=_owner()
    if case=="value_overflow":
        b.w_v.fill_(1e38)
        ctx=torch.full_like(ctx,10.)
        match="derived reward scalar is nonfinite"
    elif case=="eligibility_overflow":
        b.e_pre.fill_(3e38)
        ctx=torch.full_like(ctx,3e38)
        match="derived reward tensor is nonfinite"
    else:
        b.w_v.fill_(1e10)
        ctx=ctx.half()
        match="derived reward scalar is nonfinite"
    old=_digest(b); ids=_same_object_ids(b)
    with pytest.raises(ValueError,match=match):
        b.reward(1.,ctx,1.,0.)
    assert _digest(b)==old and _same_object_ids(b)==ids and b._last_action==0


def test_bad_context_rejected_before_dtype_migration_or_pending_action_removal():
    b,ctx=_owner()
    old=_digest(b); ids=_same_object_ids(b)
    with pytest.raises(ValueError,match="refusing to discard learned"):
        b.reward(.5,torch.ones(4,dtype=torch.float64),1.,0.)
    assert _digest(b)==old and _same_object_ids(b)==ids and b._last_action==0
    b.reward(.5,ctx,1.,0.)
    assert b._last_action is None


@pytest.mark.skipif(not torch.cuda.is_available(),reason="CUDA unavailable")
def test_cuda_valid_reference_and_finite_overflow_rejection():
    actual,ctx=_owner(device="cuda")
    reference,_=_owner(device="cuda")
    old=_digest(actual); ids=_same_object_ids(actual)
    with pytest.raises(ValueError,match="derived reward tensor is nonfinite"):
        actual.reward(1e308,ctx,1.,0.)
    assert _digest(actual)==old and _same_object_ids(actual)==ids
    assert actual.reward(.5,ctx,1.,0.)==_reference_reward(reference,.5,ctx,1.,0.)
    assert _digest(actual)==_digest(reference)
