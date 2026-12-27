"""CPU references for CAM-Dynamics D4/D5/D6 and old/new learning guards."""
from dataclasses import replace

import numpy as np
import pytest

from tools.probes.cam_research.cam_credit import (
    ConsolidationEvidence, audit_stp_finite_difference, continual_learning_metrics,
    fit_vector_feedback, project_protected_update, propagate_credit_trace,
    propose_conservative_consolidation, propose_genesis_consolidation,
    snapshot_genesis_owner, stp_resource_trace, stp_trace_from_snapshot,
)


def test_chain_rule_reproduces_delayed_nonzero_credit():
    a = np.full((20, 1, 1), .94)
    b = np.zeros_like(a); b[0, 0, 0] = .3
    trace = propagate_credit_trace(a, b)
    q = .7 * trace[-1, 0, 0]
    derivative = (.8*q - .4) * .8 * trace[-1, 0, 0]
    assert derivative == pytest.approx(-.02578744933454071, rel=1e-12)
    assert trace[0, 0, 0] == 0.
    assert trace[-1, 0, 0] > 0.
    with pytest.raises(ValueError):
        propagate_credit_trace(a[:, :0], b)


@pytest.mark.parametrize("order", ["recover_then_spend", "spend_then_recover"])
def test_stp_chain_matches_finite_difference_and_state_path_survives_delay(order):
    x = np.full((6, 2), .2); w = np.array([[.4, .15], [-.3, .25]])
    u = np.full((2, 2), .8); mask = np.array([[True, False], [True, True]])
    direction = np.zeros_like(x); direction[0, 0] = .4
    wd = np.full_like(w, .03); rd = np.full_like(u, -.01)
    report = audit_stp_finite_difference(x, w, u, mask, direction, weight_direction=wd,
                                        resource_direction=rd, dt=np.arange(1., 7.),
                                        resource_order=order, stp_gain=.7)
    assert report.valid.all()
    assert report.max_absolute_error < 2e-10
    assert np.abs(report.state_term[-1]).sum() > 0
    assert np.abs(report.analytic[-1] - report.direct_only[-1]).sum() > 0
    # No borrowing aliased native arrays.
    np.testing.assert_array_equal(x, np.full((6, 2), .2))
    np.testing.assert_array_equal(u, np.full((2, 2), .8))


def test_pure_delayed_stp_sensitivity_separate_from_output_spike_path():
    x = np.array([[.5], [.1], [.2]])
    dx = np.array([[[1.]], [[0.]], [[0.]]])
    r = stp_resource_trace(x, [[1.]], [[.8]], [[True]], pre_sensitivity=dx)
    err = np.array([[0.], [0.], [1.]])
    g, direct, through_state = r.gradient(err)
    assert direct[0] == 0
    assert through_state[0] < 0 and g[0] == through_state[0]
    assert not r.branch_kinks.any()


def test_mask_clamp_and_zero_tick():
    r = stp_resource_trace([[.4], [.2]], [[.3], [.2]], [[.1], [.1]], [[True], [False]],
                           pre_sensitivity=np.ones((2,1,1)), dt=[0.,1.])
    np.testing.assert_array_equal(r.resources[0],r.resources[1])
    assert r.drives[1,1] == 0
    assert r.resource_sensitivity[-1,1,0,0] == 0
    assert r.drives[0,1] == 0
    # Exact floor hit and nonzero upstream direction: no gradient claim.
    x = np.array([[.5], [.5]]); u = np.array([[.125]])
    # gloss no recovery, .125 - .075=.05 represented with the same arithmetic.
    u[0,0] = .05 + .15*.5
    rr = stp_resource_trace(x, [[1.]], u, [[True]], glutamine_rate=0.,
                            pre_sensitivity=np.ones((2,1,1)))
    assert rr.branch_kinks[0,0,0,0]
    assert not rr.drive_valid[1,0,0]
    with pytest.raises(ValueError, match="directional"):
        rr.gradient([[0.], [1.]])


def test_invalid_stp_direction_and_shapes_rejected():
    a = audit_stp_finite_difference([[1.], [.4]], [[1.]], [[.8]], [[True]], [[1.], [0.]])
    assert a.max_absolute_error is None and not a.valid.any()
    with pytest.raises(ValueError):
        stp_resource_trace([[.5]], [[1.]], [[.8]], [[1]])
    with pytest.raises(ValueError):
        stp_resource_trace([[np.nan]], [[1.]], [[.8]], [[True]])
    with pytest.raises(ValueError):
        stp_resource_trace([[.5]], [[1.]], [[.8]], [[True]], pre_sensitivity=np.ones((1,1,2)), weight_sensitivity=np.ones((1,1,1)))


def test_vector_feedback_rank_two_beats_scalar_and_remains_family_disjoint():
    x = np.array([[1.,0.],[-1.,0.],[0.,1.],[0.,-1.],[1.,1.],[1.,-1.],[-1.,1.],[-1.,-1.]])
    y = x @ np.array([[1.,1.],[1.,-1.]])
    ids = ["train-a"]*2 + ["train-b"]*2 + ["dev-a"]*2 + ["dev-b"]*2
    args = dict(train_families=["train-a","train-b"], dev_families=["dev-a","dev-b"], ridge=1e-7)
    one = fit_vector_feedback(x,y,ids,rank=1,**args)
    two = fit_vector_feedback(x,y,ids,rank=2,**args)
    assert two.heldout_rmse < 1e-6 and one.heldout_rmse > .5
    assert two.numerical_rank == 2
    assert two.heldout_cosine > .999
    assert set(two.heldout_family_rmse) == {"dev-a","dev-b"}
    np.testing.assert_allclose(two.predict(x[4:]), y[4:], atol=1e-6)
    poisoned = y.copy(); poisoned[4:] *= -10
    isolated = fit_vector_feedback(x,poisoned,ids,rank=2,**args)
    np.testing.assert_array_equal(two.coefficient, isolated.coefficient)
    with pytest.raises(ValueError):
        fit_vector_feedback(x,y,ids,rank=2,train_families=["train-a","dev-a"],dev_families=["dev-a","train-b","dev-b"])


@pytest.mark.parametrize("dtype", [np.float32,np.float64])
@pytest.mark.parametrize("sign", [1,-1])
def test_consolidation_conserves_represented_sum_and_respects_protection(dtype, sign):
    a = np.array([[.75,.25,.25,.75],[.875,.25,.25,.75]], dtype=dtype)*sign
    b = np.array([[.5,.5,.5,.5],[.5,.5,.5,.5]], dtype=dtype)*sign
    mask = np.array([[True,True,False,True],[True,True,True,True]])
    hard = np.zeros_like(mask); hard[0,1]=True
    admitted = np.ones_like(mask); admitted[0,3]=False
    cap = np.ones_like(a); cap[1,1]=.125
    bounds = (0.,1.) if sign==1 else (-1.,0.)
    p = propose_conservative_consolidation(a,b,mask,hard,admitted,fraction=.5,
                                           slow_bounds=bounds,fast_bounds=bounds,max_transfer=cap)
    assert p.effective_sum_equal and not p.execution_permitted
    assert p.applied[0,0] == sign*.25
    assert p.applied[1,0] == sign*.125
    assert p.applied[1,1] == sign*.125
    assert not p.applied[0,1:].any()
    np.testing.assert_array_equal(p.slow+p.fast,a+b)
    np.testing.assert_array_equal(p.slow[~p.eligible],a[~p.eligible])
    np.testing.assert_array_equal(p.fast[~p.eligible],b[~p.eligible])
    assert a[0,0] == sign*.75 and b[0,0] == sign*.5


def test_quantization_incompatible_capture_declines():
    a=np.array([[.5]], dtype=np.float32); b=np.array([[1e-12]], dtype=np.float32)
    p=propose_conservative_consolidation(a,b,[[True]],[[False]],[[True]],fraction=.5,
                                         slow_bounds=(0,1),fast_bounds=(0,1))
    assert p.representation_rejected[0,0] and p.applied[0,0] == 0
    np.testing.assert_array_equal(p.slow,a); np.testing.assert_array_equal(p.fast,b)


def test_projected_update_respects_old_response_hard_mask_and_budget():
    d=np.array([[5.,2.,-3.],[1.,4.,5.]])
    old=np.array([[1.,1.,0.]])
    m=np.array([[True,True,False],[False,True,True]])
    p=project_protected_update(d,old,m,budget=.75,cost=[[2.,1.,1.],[1.,1.,1.]],max_update=.5)
    assert p.weighted_l1_cost <= .75 and p.protected_response_linf < 1e-10
    assert p.free_dimensions_by_row == (1,1)
    assert np.any(p.delta != 0) and np.all(p.delta[~m] == 0)
    assert np.max(np.abs(p.delta)) <= .5 and not p.execution_permitted
    np.testing.assert_allclose(p.delta @ old.T, 0, atol=1e-10)
    full=project_protected_update(d, np.eye(3), np.ones_like(m), budget=1.)
    assert full.free_dimensions_by_row == (0,0) and not full.delta.any()


def test_retention_and_new_acquisition_separated_without_zero_baseline_success():
    m=continual_learning_metrics([.8,.0,.9],[.76,1.,.0],[.7,.8], old_observed=[True,True,False],
                                 fresh_scores=[.5,.6], steps_to_target=[10,20], fresh_steps=[20,40], retention_floor=.94)
    assert m.positive_baseline_count == 1 and m.old_observed_count == 2
    assert m.baseline_unproven_indices == (1,) and m.old_unobserved_indices == (2,)
    assert m.mean_old_retention_ratio == pytest.approx(.95)
    assert m.mean_forward_transfer == pytest.approx(.2)
    assert m.mean_acquisition_speed_ratio == 2 and m.retention_pass is None
    failed=continual_learning_metrics([.8,.0],[.5,1.],[.9])
    assert failed.retention_pass is False
    assert continual_learning_metrics([0.],[0.],[.9]).retention_pass is None
    assert continual_learning_metrics([.8],[.8],[.9]).retention_pass is True


def test_native_small_snapshot_resource_reference_and_consolidation_receipt():
    torch=pytest.importorskip("torch")
    from ziwago.config import USSynapseCfg
    from ziwago.core.synapse import GenesisSynapse, SCAFFOLD_HARD, SCAFFOLD_SOFT
    syn=GenesisSynapse(3,2,USSynapseCfg(density=1.),seed=43)
    syn.externally_clocked=True; syn.enable_scaffold=True
    syn.mask[1,2]=False
    syn.w_slow.fill_(.25); syn.w_fast.fill_(.125); syn.u_syn.fill_(.75)
    syn.w_slow[1,2]=0.; syn.w_fast[1,2]=0.
    syn.scaffold_state[0,0]=SCAFFOLD_HARD
    syn.scaffold_state[0,1]=SCAFFOLD_SOFT
    syn.v_max_soft=.03125
    syn.pinned_block_mask=torch.zeros_like(syn.mask); syn.pinned_block_mask[0,2]=True
    before={n:getattr(syn,n).clone() for n in ("w_slow","w_fast","u_syn","mask","scaffold_state","eligibility")}
    snapshot=snapshot_genesis_owner(syn,owner_id="col0/FF",source_sha256="a"*64,tick=5)
    evidence=ConsolidationEvidence(snapshot.owner_id,snapshot.source_sha256,snapshot.snapshot_sha256,5,"replay-id",np.ones_like(snapshot.mask),np.ones_like(snapshot.mask))
    p=propose_genesis_consolidation(snapshot,evidence,fraction=.5)
    assert p.applied[0,0]==0 and p.applied[0,1]==.03125 and p.applied[0,2]==0 and p.applied[1,2]==0
    assert p.applied[1,0] > 0 and p.effective_sum_equal
    with pytest.raises(ValueError):
        propose_genesis_consolidation(snapshot,replace(evidence,observed_tick=6),fraction=.5)
    with pytest.raises(ValueError):
        propose_genesis_consolidation(snapshot,replace(evidence,owner_id="col1/FF"),fraction=.5)
    x=np.array([[.5,.25,.0],[1.,0.,.5],[.0,.0,.0]],dtype=np.float32)
    trace=stp_trace_from_snapshot(snapshot,x,dt=1.)
    for n,v in before.items():
        assert torch.equal(getattr(syn,n),v), n
    # Real external clock owner updates. Compare resource math alone, not full trajectory.
    for t, row in enumerate(x):
        syn.advance_time(1.,s_pre=torch.tensor(row),s_post=torch.zeros(2),
                         decay_weights=False,plasticity_enabled=False,spend_resource=True)
        np.testing.assert_allclose(syn.u_syn.numpy(),trace.resources[t+1],atol=2e-7,rtol=0.)


def test_multiscale_credit_ages_across_silence_rejects_missing_history_for_reward():
    from tools.probes.cam_research.cam_credit import multiscale_eligibility
    a = np.array([[True,True],[False,False],[False,False]])
    obs = np.array([[True,True],[True,False],[True,True]])
    z = np.array([[1.,2.],[0.,0.],[0.,0.]])
    r=multiscale_eligibility(z,a,obs,elapsed_ms=[1.,2.,3.],taus_ms=[2.,4.],coefficients=[.25,.75],teaching_modulator=[0.,0.,-2.])
    expected=-2*(.25*np.exp(-5./2.)+.75*np.exp(-5./4.))
    assert r.update_proposal[0]==pytest.approx(expected)
    assert r.update_proposal[1]==0. and not r.valid[-1,1]
    assert r.updates_disqualified == 1 and not r.complete
    with pytest.raises(ValueError):
        multiscale_eligibility(z,np.ones_like(a),obs,elapsed_ms=1.)


def test_exposure_receipt_adapter_refuses_gaps_and_foreign_owner():
    torch=pytest.importorskip("torch")
    from ziwago.config import USSynapseCfg
    from ziwago.core.synapse import GenesisSynapse
    from tools.probes.cam_research.cam_credit import ExposureCreditFrame, stp_trace_from_receipts
    syn=GenesisSynapse(2,1,USSynapseCfg(density=1.),seed=43)
    snap=snapshot_genesis_owner(syn,owner_id="col/rec",source_sha256="f"*64,tick=5)
    f=ExposureCreditFrame(snap.owner_id,snap.source_sha256,6,"evt6",1.,np.array([.5,.1]),True)
    second=replace(f,physical_tick=7,event_id="evt7",pre_event=np.array([0.,0.]))
    r=stp_trace_from_receipts(snap,[f,second])
    assert r.resources.shape==(3,1,2)
    with pytest.raises(ValueError):
        stp_trace_from_receipts(snap,[f,replace(second,physical_tick=8)])
    with pytest.raises(ValueError):
        stp_trace_from_receipts(snap,[replace(f,owner_id="other")])
    with pytest.raises(ValueError):
        stp_trace_from_receipts(snap,[replace(f,observed=False)])
    with pytest.raises(ValueError):
        stp_trace_from_receipts(snap,[f,replace(second,event_id="evt6")])
