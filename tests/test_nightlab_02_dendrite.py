"""Night Lab 02: staged real dendritic-owner physical event admission."""
import pytest
import torch
from ziwago.core.dendrite import DendriticTree
from test_wave30_physics_contracts import digest


def _tree(deep=True):
    tree = DendriticTree(2, 3, n_branch=7 if deep else 3, seed=3,
                         enable_deep_7level=deep)
    tree.step(torch.tensor([[.3,.5,.7]]), torch.ones(1,2))
    return tree


@pytest.mark.parametrize('bad', ['x_in', 'soma_spikes', 'apical_potential'])
@pytest.mark.parametrize('v', [float('nan'), float('inf'), -float('inf')])
@pytest.mark.parametrize('batch', [1,2])
def test_nonfinite_event_never_advances_dendritic_owner(bad,v,batch):
    t=_tree()
    t.strict_event_integrity=True
    params=dict(x_in=torch.full((batch,3),.4), soma_spikes=torch.zeros(batch,2),
                apical_potential=torch.full((batch,2),-46.))
    params[bad][0,0]=v
    receipt=[]
    before=digest(t)
    with pytest.raises(ValueError,match='finite'):
        t.step(**params,plateau_receipt=receipt)
    assert digest(t)==before and receipt==[]


@pytest.mark.parametrize('deep',[False,True])
@pytest.mark.parametrize('batch',[1,2])
def test_finite_input_projection_overflow_rejected_before_reset(deep,batch):
    t=_tree(deep)
    t.strict_event_integrity=True
    t.mask.zero_();t.w_syn[0].fill_(2.)
    x=torch.full((batch,3),torch.finfo(torch.float32).max)
    before=digest(t)
    with pytest.raises(ValueError,match='finite'):
        t.step(x,torch.zeros(batch,2))
    assert digest(t)==before


def test_finite_input_branch_voltage_overflow_rejected():
    t=_tree(False)
    t.strict_event_integrity=True
    t.mask.zero_();t.w_syn[0].fill_(1.)
    x=torch.full((1,3),1e36)  # finite projection, finite voltage as yet
    t.w_syn[0].fill_(3.)  # 9e36 * 60 > FP32 max
    before=digest(t)
    with pytest.raises(ValueError,match='finite'):
        t.step(x,torch.zeros(1,2))
    assert digest(t)==before


@pytest.mark.parametrize('idle',[False,True])
def test_bap_age_advance_overflow_does_not_partially_advance_clock(idle):
    t=_tree()
    t.bap_time.fill_(torch.finfo(torch.float32).max*.75)
    dt=torch.finfo(torch.float32).max*.75
    before=digest(t)
    with pytest.raises(ValueError,match='finite'):
        if idle: t.advance_idle(dt)
        else: t.step(torch.zeros(1,3),torch.zeros(1,2),dt=dt)
    assert digest(t)==before


def test_valid_previous_spike_with_large_age_resets_bap_clock():
    t=_tree()
    t.bap_time.fill_(torch.finfo(torch.float32).max*.75)
    t.step(torch.zeros(1,3), torch.ones(1,2),dt=1.)
    assert torch.equal(t.bap_time,torch.ones_like(t.bap_time))


def test_invalid_receipt_container_rejected_before_writes():
    t=_tree()
    before=digest(t)
    with pytest.raises(TypeError,match='plateau_receipt'):
        t.step(torch.zeros(1,3),torch.zeros(1,2),plateau_receipt=())
    assert digest(t)==before


def test_legal_batch_resize_receipt_and_somatic_target_preserved():
    t=_tree()
    receipt=[]
    s=torch.tensor([[0.,1.],[1.,0.]])
    r=t.step(torch.ones(2,3),s,apical_potential=torch.full((1,2),-45.),plateau_receipt=receipt)
    assert r.shape==(2,2) and len(receipt)==1
    assert torch.equal(receipt[0], t.plateau>0)
    assert torch.equal(t._last_somatic_target,s)


def test_resize_validates_actual_base_threshold_before_discarding_current_batch():
    t=_tree()
    t.theta_ca_base=float('nan')
    before=digest(t)
    with pytest.raises(ValueError,match='resize theta_ca'):
        t.step(torch.zeros(2,3),torch.zeros(2,2))
    assert digest(t)==before


def test_guard_flag_invalid_type_rejects_before_state_writes():
    t=_tree()
    t.strict_event_integrity='True'
    before=digest(t)
    with pytest.raises(TypeError,match='strict_event_integrity'):
        t.step(torch.zeros(1,3),torch.zeros(1,2))
    assert digest(t)==before


def test_internal_receiving_dtype_overflow_in_strict_teaching_target():
    t=_tree()
    t.strict_event_integrity=True
    before=digest(t)
    with pytest.raises(ValueError,match='finite'):
        t.step(torch.zeros(1,3),torch.full((1,2),1e300,dtype=torch.float64))
    assert digest(t)==before


def test_strict_guard_preserves_exact_valid_dynamics_and_receipts():
    a,b=_tree(),_tree()
    b.strict_event_integrity=True
    g=torch.Generator().manual_seed(7)
    for i in range(12):
        n=1 if i<6 else 3
        x=torch.randn(n,3,generator=g)
        s=(torch.rand(n,2,generator=g)<.5).float()
        p=torch.randn(1,2,generator=g)-60
        ra,rb=[],[]
        va=a.step(x,s,p,plateau_receipt=ra)
        vb=b.step(x,s,p,plateau_receipt=rb)
        assert torch.equal(va,vb) and torch.equal(ra[0],rb[0])
        if i%2:a.advance_idle(.75);b.advance_idle(.75)
        # Configuration is intentionally different, compare all physiological
        # serialized fields without permanently changing the opt-in setting.
        del b.strict_event_integrity
        assert digest(a)==digest(b)
        b.strict_event_integrity=True
