"""Wave35 exact physical exposure receipts for local dendritic teaching."""
import copy
import pytest
import torch

from ziwago.cortex.moe_cortex import SparselyGatedCorticalMoE
from ziwago.cortex.spiking_language import SpikingLanguageLoop
from ziwago.organism.trainer_handoff import data_sha256


def context(t):
    return dict(tick=t, zone_atp=torch.ones(2), zone_ado=torch.zeros(2),
                p_release=1., da_phasic=.2, is_sleep_tick=False, learning_enabled=True)


def owner():
    torch.manual_seed(123)
    m = SparselyGatedCorticalMoE(2, 32, 8)
    for c in m.columns:
        c.pyr.cfg.stochastic = False
    return m


def step(m, tick, x=None):
    if x is None:
        x = torch.full((8,), float(tick))
    return m.step(x, route_lock_ids=[0, 1], learn=False,
                  organism_context=context(tick), capture_mesh_eligibility=True)


def receipt(c, tick):
    return c._trace_ring[c._trace_ring_tick_id.index(tick)]


def sha(m):
    return data_sha256(m.export_state_dict())


def test_native_two_tick_credit_matches_independent_historical_alpha_oracle():
    m = owner()
    step(m, 1, torch.zeros(8))
    c = m.columns[0]
    ticks = receipt(c, 1)
    event = ticks[8]
    assert event[:2] == ("branch-credit-v1", 1)
    assert torch.equal(event[2], c.dendrite._last_branch_act)
    assert event[2].data_ptr() != c.dendrite._last_branch_act.data_ptr()
    first_act = event[2].clone()
    step(m, 2, torch.ones(8) * 3.)
    assert (c.dendrite._last_branch_act - first_act).abs().max() > .1
    assert torch.equal(receipt(c, 1)[8][2], first_act)
    alpha_before = c.dendrite.alpha.clone()
    current_act = c.dendrite._last_branch_act.clone()
    current_on = c.dendrite._last_on.clone()
    current_sst = c.sst.clone()
    eff = c.inject_apical_error(torch.full((32,), .5), tick_id=1)
    # Independent existing local-rule computation with the recorded exposure.
    act, on = event[2:4]
    lr = 1.5e-3 * .65
    def delta_for(a, p):
        participation = ((a > 0) | (p > 0)).to(a.dtype).amax(dim=0)
        return lr * (eff.unsqueeze(-1) * a).mean(dim=0) * participation
    expected = (alpha_before + delta_for(act, on)).clamp(.1, 2.5)
    wrong = (alpha_before + delta_for(current_act, current_on)).clamp(.1, 2.5)
    assert torch.equal(c.dendrite.alpha, expected)
    assert (wrong - expected).abs().max() > 5e-5
    assert torch.equal(c.dendrite._last_branch_act, current_act)
    assert torch.equal(c.dendrite._last_on, current_on)
    assert torch.equal(c.sst, current_sst)
    assert torch.equal(receipt(c, 1)[8][2], first_act)


def test_native_plateau_and_sst_teaching_uses_actual_historical_state():
    m = owner()
    c = m.columns[0]
    # Controlled native starting compartments, not fabricated post-step traces.
    c.dendrite.plateau.fill_(3.)
    c.v_sst.fill_(1.)
    step(m, 1, torch.ones(8))
    ev = receipt(c, 1)[8]
    assert ev[3].count_nonzero() > 0
    assert ev[4].abs().max() > 1e-5
    c.dendrite.plateau.zero_()
    c.v_sst.zero_()
    step(m, 2, torch.zeros(8))
    assert not torch.equal(ev[3], c.dendrite._last_on)
    assert not torch.equal(ev[4], c.sst)
    wa = c.dendrite.w_apical_gate.clone()
    ws = c.w_sst_in.clone()
    syn = c.dendrite.w_syn.clone()
    eff = c.inject_apical_error(torch.full((32,), .5), tick_id=1)
    c.learn_apical_gate_for_tick(eff, f_mod=.75, tick_id=1)
    expected_wa = (wa + 1.5e-3 * .75 * .5 * (eff.unsqueeze(-1)*ev[3]).mean(0)).clamp(-1.5, 1.5)
    expected_ws = (ws + .002*torch.outer(ev[4].clamp(0,2), eff.mean(0))).clamp(.02, 1.5)
    x = receipt(c,1)[0]
    branch_err=(eff.unsqueeze(-1)*(.45+.55*ev[3])).mean(dim=1)
    mask=(torch.arange(c.dendrite.k).unsqueeze(1)==c.dendrite.mask.unsqueeze(0)).float()
    expected_syn=(syn + 1.5e-3*.65*1.6*torch.einsum("bk,bd->kd",branch_err,x)/x.shape[0]*mask).clamp(-3,3)
    assert torch.equal(c.dendrite.w_apical_gate, expected_wa)
    assert torch.equal(c.w_sst_in, expected_ws)
    assert torch.equal(c.dendrite.w_syn, expected_syn)
    assert not torch.equal(wa, expected_wa)
    assert not torch.equal(ws, expected_ws)


def test_legacy_historical_receipt_skips_branch_sst_and_gate_but_keeps_error():
    m = owner()
    step(m, 1)
    step(m, 2)
    c = m.columns[0]
    slot = c._trace_ring_tick_id.index(1)
    c._trace_ring[slot] = c._trace_ring[slot][:8]
    before = [t.clone() for t in (c.dendrite.alpha,c.dendrite.w_syn,c.dendrite.w_apical_gate,c.w_sst_in)]
    eff = c.inject_apical_error(torch.full((32,), .5), tick_id=1)
    assert eff.abs().max() > 0.
    assert c.learn_apical_gate_for_tick(eff, tick_id=1) == 0.
    assert all(torch.equal(a,b) for a,b in zip(before,(c.dendrite.alpha,c.dendrite.w_syn,c.dendrite.w_apical_gate,c.w_sst_in)))
    # Latest legacy exposure is identifiable: no historical cache substitution.
    latest = copy.deepcopy(c)
    last_slot = latest._trace_ring_tick_id.index(2)
    latest._trace_ring[last_slot] = latest._trace_ring[last_slot][:8]
    eff1 = c.inject_apical_error(torch.full((32,), .5),tick_id=2)
    eff2 = latest.inject_apical_error(torch.full((32,), .5),tick_id=2)
    c.learn_apical_gate_for_tick(eff1,tick_id=2)
    latest.learn_apical_gate_for_tick(eff2,tick_id=2)
    assert torch.equal(eff1,eff2)
    assert torch.equal(c.dendrite.alpha,latest.dendrite.alpha)
    assert torch.equal(c.dendrite.w_syn,latest.dendrite.w_syn)
    assert torch.equal(c.w_sst_in,latest.w_sst_in)
    assert torch.equal(c.dendrite.w_apical_gate,latest.dendrite.w_apical_gate)


def test_overwritten_and_idle_receipts_fail_closed_without_owner_mutation():
    m = owner()
    for tick in range(1,6):
        step(m,tick)
    c=m.columns[0]
    assert 1 not in c._trace_ring_tick_id
    before=sha(m)
    e=c.inject_apical_error(torch.ones(32),tick_id=1)
    assert not e.any()
    assert c.learn_apical_gate_for_tick(torch.ones(32),tick_id=1)==0.
    assert sha(m)==before
    c.advance_idle(2.)
    assert all(x is None for x in c._trace_ring)
    before=sha(m)
    assert not c.inject_apical_error(torch.ones(32),tick_id=5).any()
    assert c.learn_apical_gate_for_tick(torch.ones(32),tick_id=5)==0.
    assert sha(m)==before


@pytest.mark.parametrize("dynamic", [False, True])
def test_same_instance_snapshot_restore_preserves_versioned_ring(dynamic):
    m=owner()
    step(m,1);step(m,2)
    c=m.columns[0]
    original=sha(m)
    ring_hash=data_sha256(c._trace_ring)
    snap=m.export_dynamic_state_dict() if dynamic else m.export_state_dict()
    step(m,3);step(m,4)
    if dynamic:
        m.load_dynamic_state_dict(snap)
        # Selective generation snapshots omit some plasticity/chemical state
        # deliberately. They restore their declared paths, not all owner data.
        assert data_sha256(m.export_dynamic_state_dict()) == data_sha256(snap)
    else:
        m.load_state_dict(snap, remove_missing_attributes=True)
        assert sha(m)==original
    assert c is m.columns[0]
    assert data_sha256(c._trace_ring)==ring_hash
    if dynamic:
        return
    alpha_before=c.dendrite.alpha.clone()
    hash_before=data_sha256(c._trace_ring)
    e=c.inject_apical_error(torch.ones(32)*.5,tick_id=1)
    c.learn_apical_gate_for_tick(e,tick_id=1)
    c.inject_apical_error(torch.ones(32)*.5,tick_id=1)
    assert not torch.equal(c.dendrite.alpha,alpha_before)
    assert data_sha256(c._trace_ring)==hash_before


def test_native_sll_calls_exact_receipts_for_each_physical_frame(monkeypatch):
    m=owner()
    for c in m.columns:
        c.pyr.cfg.c_m=.1
        c.w_ff.w_slow.fill_(2.)
        c.w_ff.mask.fill_(True)
        c.w_ff.enable_block_sparse=False
        c.dendrite.plateau.fill_(4.)
    a=step(m,1,torch.ones(8)*3.)
    for c in m.columns:
        c.dendrite.plateau.zero_()
    b=step(m,2,torch.ones(8)*3.)
    b.zone_event_frames=tuple(a.zone_event_frames)+tuple(b.zone_event_frames)
    assert any((f.mesh_final_source>=0).any() for f in b.zone_event_frames)
    received=[]
    for cid,c in enumerate(m.columns):
        orig=c.dendrite.learn_apical_gate
        def spy(error,*args,orig=orig,cid=cid,**kwargs):
            received.append((cid,kwargs["on_evidence"].clone()))
            return orig(error,*args,**kwargs)
        monkeypatch.setattr(c.dendrite,"learn_apical_gate",spy)
    loop=SpikingLanguageLoop(m,seed=20)
    loop.ensure_tokens([101,102])
    report=loop.learn(b,102,loop.token_ids)
    assert report["updated"] is True
    assert len(received)==4
    for i,(cid,actual) in enumerate(received):
        assert torch.equal(actual,receipt(m.columns[cid],i//2+1)[8][3])

@pytest.mark.parametrize("kind", ["stamp", "shape", "nan"])
def test_malformed_versioned_receipt_rejected_before_local_effect(kind):
    m=owner()
    step(m,1);step(m,2)
    c=m.columns[0]
    slot=c._trace_ring_tick_id.index(1)
    trace=c._trace_ring[slot]
    ev=list(trace[8])
    if kind=="stamp":
        ev[1]=2
    elif kind=="shape":
        ev[2]=ev[2][:,:,:-1]
    else:
        ev[3]=torch.full_like(ev[3],float("nan"))
    c._trace_ring[slot]=trace[:8]+(tuple(ev),)
    before=sha(m)
    with pytest.raises(ValueError,match="historical dendritic receipt"):
        c.inject_apical_error(torch.ones(32),tick_id=1)
    assert sha(m)==before
    with pytest.raises(ValueError,match="historical dendritic receipt"):
        c.learn_apical_gate_for_tick(torch.ones(32),tick_id=1)
    assert sha(m)==before

def test_inactive_zone_latest_legacy_slot_is_not_current_physical_receipt():
    m=SparselyGatedCorticalMoE(3,32,8)
    def ctx(t):
        return dict(tick=t,zone_atp=torch.ones(3),zone_ado=torch.zeros(3),
                    p_release=1.,learning_enabled=True,is_sleep_tick=False)
    m.step(torch.ones(8),route_lock_ids=[0,1],learn=False,organism_context=ctx(1))
    c=m.columns[0]
    slot=c._trace_ring_tick_id.index(1)
    c._trace_ring[slot]=c._trace_ring[slot][:8]
    m.step(torch.ones(8),route_lock_ids=[1,2],learn=False,organism_context=ctx(2))
    assert c._mod_ctx["clock_tick"]==2
    before=[v.clone() for v in (c.dendrite.alpha,c.dendrite.w_syn,c.dendrite.w_apical_gate,c.w_sst_in)]
    eff=c.inject_apical_error(torch.ones(32)*.5,tick_id=1)
    assert c.learn_apical_gate_for_tick(eff,tick_id=1)==0.
    assert all(torch.equal(a,b) for a,b in zip(before,(c.dendrite.alpha,c.dendrite.w_syn,c.dendrite.w_apical_gate,c.w_sst_in)))
