"""Standalone DDM derived-numeric admission; not Flat policy/learning."""
import math
from dataclasses import asdict
import pytest
import torch
from ziwago.action.basal_ganglia import BasalGanglia, BGOut
from ziwago.config import BasalGangliaCfg
from ziwago.core.local_rng import randn_like
from ziwago.organism.trainer_handoff import data_sha256

def digest(b):
    return data_sha256(dict(cfg=asdict(b.cfg), context=b._context_dim,
        go=b.w_go,nogo=b.w_nogo,value=b.w_v,acc=b.acc,pre=b.e_pre,
        elapsed=b._pending_ms,action=b._last_action,vprev=b.v_prev,
        seed=b._noise_seed,streams={k:g.get_state() for k,g in b._noise_streams.items()}))

def identities(b):
    return [id(x) for x in (b.w_go,b.w_nogo,b.w_v,b.acc,b.e_pre,b._noise_streams)] + [id(g) for g in b._noise_streams.values()]

def legacy_step(b,ctx,ox=0.,ado=0.,ht=0.,da_d2_shift=0.,meta_threshold_boost=0.,dt_ms=1.):
    """Previous native valid-input step, including exact operation order."""
    dt=float(dt_ms);ctx=b._prepare_context(ctx);c=b.cfg
    go=(ctx @ b.w_go.t()).squeeze(0);nogo=(ctx @ b.w_nogo.t()).squeeze(0)
    v=go-nogo
    v=v+(c.k_het*ado-.35*float(da_d2_shift))*nogo*-.5
    conflict=b._conflict(v)
    noise=randn_like(b.acc,b)*(c.sigma_ddm*math.sqrt(dt))
    b.acc=b.acc+dt*(v-c.leak*b.acc)+noise
    b._pending_ms+=dt
    a=b.threshold(v,ox,ado,ht,meta_boost=meta_threshold_boost,conflict=conflict)
    win=int(b.acc.argmax().item());decided=bool(b.acc[win].item()>a)
    action=torch.full((1,),-1,device=ctx.device,dtype=torch.long)
    elapsed=b._pending_ms
    if decided:
        action[0]=win;b._last_action=win;b.acc.zero_();b._pending_ms=0.
    value=(ctx@b.w_v.unsqueeze(-1)).reshape(1)
    return BGOut(action,decided,elapsed,conflict,a,value)

def out_digest(out):
    return data_sha256(vars(out))

@pytest.mark.parametrize('device',['cpu',pytest.param('cuda',marks=pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA unavailable'))])
@pytest.mark.parametrize('dtype',[torch.float32,torch.float64])
@pytest.mark.parametrize('width',[4,7])
def test_exact_ordinary_native_trajectory(device,dtype,width):
    a=BasalGanglia(BasalGangliaCfg(n_actions=4,a0=.18),seed=71)
    b=BasalGanglia(BasalGangliaCfg(n_actions=4,a0=.18),seed=71)
    for i in range(24):
        x=torch.linspace(-.8,1.3,width,dtype=dtype,device=device)*(1+i/24)
        if i==12: x=x.to(torch.float32 if dtype==torch.float64 else torch.float64)
        kwargs=dict(ox=.2,ado=.1,ht=.3,da_d2_shift=-.05,meta_threshold_boost=.02,dt_ms=(.5,1.,2.)[i%3])
        before=[id(g) for g in a._noise_streams.values()]
        actual=a.step(x,**kwargs);ref=legacy_step(b,x,**kwargs)
        assert out_digest(actual)==out_digest(ref)
        assert digest(a)==digest(b)
        if before:assert before==[id(g) for g in a._noise_streams.values()]
        if actual.decided:
            assert a.reward(.1,x,.7,.1)==b.reward(.1,x,.7,.1)
            assert digest(a)==digest(b)

@pytest.mark.parametrize('case',['go','dt','value','threshold','noise','late_noise','migration','pending','conflict'])
def test_finite_derived_failure_preserves_entire_owner_and_exact_retry(case):
    a=BasalGanglia(BasalGangliaCfg(n_actions=4),seed=71)
    b=BasalGanglia(BasalGangliaCfg(n_actions=4),seed=71)
    x=torch.ones(4); kwargs=dict(ox=0.,ado=0.,ht=0.)
    for owner in (a,b):
        if case in ('value','late_noise','migration','pending'):
            legacy_step(owner,x)
        if case=='go':owner.w_go.fill_(2.)
        if case=='value':owner.w_v.fill_(2e38)
        if case=='threshold':owner.cfg.alpha_ox=2.
        if case in ('noise','late_noise'):owner.cfg.sigma_ddm=1e308
        if case=='migration':owner.e_pre.fill_(1e10)
        if case=='pending':owner._pending_ms=1e308
        if case=='conflict':owner.w_go.fill_(1e38)
    if case=='go':x=torch.full_like(x,2e38)
    if case in ('dt','pending'):kwargs['dt_ms']=1e308
    if case=='threshold':kwargs['ox']=1e308
    if case=='migration':x=x.half()
    if case=='conflict':x=torch.tensor([1.,0.,0.,0.])
    before=digest(a);ids=identities(a);rng=torch.get_rng_state().clone()
    with pytest.raises(ValueError,match='derived DDM'):
        a.step(x,**kwargs)
    assert digest(a)==before==digest(b) and identities(a)==ids
    assert torch.equal(torch.get_rng_state(),rng)
    # Repair exactly the same explicitly invalid input/state on both owners.
    for owner in (a,b):
        if case in ('go','conflict'):owner.w_go.fill_(.25)
        if case=='value':owner.w_v.zero_()
        if case=='threshold':owner.cfg.alpha_ox=.3
        if case in ('noise','late_noise'):owner.cfg.sigma_ddm=.1
        if case=='migration':owner.e_pre.zero_()
        if case=='pending':owner._pending_ms=0.
    res=a.step(torch.ones(4),0.,0.,0.);ref=legacy_step(b,torch.ones(4))
    assert out_digest(res)==out_digest(ref) and digest(a)==digest(b)

@pytest.mark.parametrize('seeded',[True,False])
def test_late_noise_reject_on_first_reshape_is_state_neutral(seeded):
    b=BasalGanglia(BasalGangliaCfg(n_actions=4,sigma_ddm=1e308),seed=71)
    if not seeded:b._noise_seed=None
    before=digest(b); ids=identities(b);rng=torch.get_rng_state().clone()
    with pytest.raises(ValueError,match='derived DDM noise/accumulator'):
        b.step(torch.ones(7,dtype=torch.float32),ox=0.,ado=0.,ht=0.)
    assert before==digest(b) and ids==identities(b) and torch.equal(rng,torch.get_rng_state())

def test_legacy_cpu_default_rng_valid_path_preserves_exact_stream():
    a=BasalGanglia(BasalGangliaCfg(n_actions=4),seed=71)
    b=BasalGanglia(BasalGangliaCfg(n_actions=4),seed=71)
    a._noise_seed=b._noise_seed=None
    original=torch.get_rng_state().clone()
    try:
        torch.manual_seed(211)
        start=torch.get_rng_state().clone()
        aa=[out_digest(a.step(torch.ones(4),.1,.2,.3)) for _ in range(8)]
        final=torch.get_rng_state().clone()
        torch.set_rng_state(start)
        bb=[out_digest(legacy_step(b,torch.ones(4),.1,.2,.3)) for _ in range(8)]
        assert aa==bb and digest(a)==digest(b) and torch.equal(final,torch.get_rng_state())
    finally:torch.set_rng_state(original)

@pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA unavailable')
def test_cuda_late_noise_refusal_and_same_device_retry():
    a=BasalGanglia(BasalGangliaCfg(n_actions=4),seed=71)
    b=BasalGanglia(BasalGangliaCfg(n_actions=4),seed=71)
    x=torch.ones(4,device='cuda')
    assert out_digest(a.step(x,0.,0.,0.))==out_digest(legacy_step(b,x))
    a.cfg.sigma_ddm=b.cfg.sigma_ddm=1e308
    before=digest(a);ids=identities(a);rng=torch.cuda.get_rng_state().clone()
    with pytest.raises(ValueError,match='derived DDM noise/accumulator'):
        a.step(x,0.,0.,0.)
    assert digest(a)==before==digest(b) and identities(a)==ids
    assert torch.equal(rng,torch.cuda.get_rng_state())
    a.cfg.sigma_ddm=b.cfg.sigma_ddm=.1
    assert out_digest(a.step(x,0.,0.,0.))==out_digest(legacy_step(b,x))
    assert digest(a)==digest(b)


def test_conflict_negative_logit_overflow_not_masked_by_softmax():
    a=BasalGanglia(BasalGangliaCfg(n_actions=4),seed=71)
    a.w_go.zero_();a.w_nogo.zero_();a.w_go[0,0]=-1e38
    x=torch.tensor([1.,0.,0.,0.])
    # The finite v has an infinite negative scaled logit but finite entropy.
    assert math.isfinite(a._conflict(a.w_go[:,0]))
    before=digest(a);ids=identities(a)
    with pytest.raises(ValueError,match='derived DDM'):
        a.step(x,0.,0.,0.)
    assert digest(a)==before and identities(a)==ids

def test_elapsed_overflow_without_tensor_overflow():
    a=BasalGanglia(BasalGangliaCfg(n_actions=4,sigma_ddm=0.),seed=71)
    x=torch.zeros(4,dtype=torch.float64)
    a.step(x,0.,0.,0.,dt_ms=1e308)
    before=digest(a);ids=identities(a)
    with pytest.raises(ValueError,match='derived DDM clock'):
        a.step(x,0.,0.,0.,dt_ms=1e308)
    assert digest(a)==before and identities(a)==ids
