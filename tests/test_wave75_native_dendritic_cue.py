"""Native Wave75 same-dose local dendritic vs instantaneous and diffuse arms."""
import pytest
import torch
from test_wave74_native_cue_excitability import _run
from test_trace_first_trainer import tiny
from test_wave45_native_memory_resilience import isolate_fixture_rng


def test_native_primary(tiny,tmp_path): _run(tiny,tmp_path,False,dendritic=True)
def test_native_replication(tiny,tmp_path): _run(tiny,tmp_path,True,dendritic=True)


def test_native_same_dose_redistribution():
    from ziwago.organism.cue_dendritic import proposals
    from ziwago.organism.replay_excitability import apply_proposal
    share=torch.tensor([[.4,.4,0.,.5],[.2,.3,.4,.5]])
    direct=torch.tensor([[1.,1.,1.,1.],[1.,0.,1.,1.]])
    eligible=torch.tensor([[True,True,True,False],[True,True,False,False]])
    voltage=torch.tensor([[-65.,-45.,-30.,-30.],[-65.,-35.,-35.,-35.]])
    plans,h,t=proposals(share,direct,eligible,voltage,-65.)
    a,b,c=(plans[k] for k in ("cue_instant","cue_dendritic","cue_dendritic_diffuse"))
    assert t[0,0]>0 and t[1,0]==0
    assert b[0,0]<a[0,0] and b[0,1]>a[0,1]
    assert b[0,2]==0 and c[0,2]>0
    assert torch.equal(a[1],b[1])
    assert bool((b[~eligible]==0).all())
    for selected in plans.values():
        assert torch.allclose(selected.sum(1),a.sum(1),rtol=0.,atol=1e-10)
        theta=torch.full_like(direct,-51.8)
        out,actual=apply_proposal(theta,selected,max_shift=1.)
        assert bool(((actual>=0)&(actual<=selected)&(actual<=1.)).all())
        assert torch.equal(theta.double()-out.double(),actual)
    # Same history -> no redistribution (including an empty sample).
    plans,_,t=proposals(share,direct,eligible,torch.full_like(voltage,-55.),-65.)
    assert bool((t.abs()<1e-12).all())
    assert torch.allclose(plans["cue_instant"],plans["cue_dendritic"],rtol=0.,atol=1e-12)
    zero,_,_=proposals(torch.zeros_like(share),direct,eligible,voltage,-65.)
    assert all(not bool(v.count_nonzero()) for v in zero.values())


@pytest.mark.parametrize("sparse",[False,True])
def test_native_pre_step_dendrite_compartment(sparse):
    from types import SimpleNamespace as NS
    from ziwago.config import USSynapseCfg,USNeuronCfg
    from ziwago.core.synapse import GenesisSynapse
    from ziwago.core.neuron import USNeuronPool
    from ziwago.scco.replay_qualification import qualified_capture
    from ziwago.scco.compartment_journal import CompartmentReplayJournal
    from ziwago.organism.replay_clearance import ClearancePlan
    from ziwago.organism.replay_excitability import ReplayCuePlan
    from ziwago.organism.threshold_recall import threshold_scope,start_ff,record_basal,current_threshold_scope
    from ziwago.organism.cue_dendritic import DENDRITIC_MODES
    syn=GenesisSynapse(4,5,USSynapseCfg(density=1.,sign="exc"))
    syn.w_slow.fill_(.25);syn.w_fast.fill_(.1);syn.tag.fill_(1.)
    syn.enable_block_sparse=sparse
    p=USNeuronPool(5,USNeuronCfg(stochastic=False))
    p.reset_state(1)
    col=NS(w_ff=syn,pyr=p)
    core=NS(learning_enabled=True,life=NS(learning_enabled=True,training_active=False),
        moe_cortex=NS(columns=[col]),chemistry=NS(tick=10,phase="awake",is_awake=True))
    journal=CompartmentReplayJournal(core,max_cells=20)
    mask=torch.zeros_like(syn.mask)
    mask[0,0]=mask[1,0]=mask[2,0]=True
    def capture(s,c,f,return_stats=True):
        return qualified_capture(s,c,f,return_stats=return_stats,contact_mask=mask,tag_reserve=.25)
    journal.capture(0,syn,torch.ones(4),.25,capture,cohort="fresh",post_mask=mask,tick=10,presentation_id="lesson")
    plan=ReplayCuePlan(ClearancePlan(journal,512),dendritic=True)
    assert plan.receipt["support"]["eligible_contacts"]==3
    core._evaluation_depth=1;core.learning_enabled=core.life.learning_enabled=False
    syn.learning_enabled=False
    before={n:getattr(syn,n).clone() for n in ("w_slow","w_fast","tag","eligibility")}
    x=torch.tensor([[1.,0.,0.,0.]])
    results={}
    for mode in ("observe",*DENDRITIC_MODES):
        p.reset_state(1)
        p.v_d[0,0]=p.cfg.e_l;p.v_d[0,1]=p.cfg.e_l+20.
        p.energy[0,2]=.4;p.refr[0,3]=2.
        past=p.v_d.flatten().tolist()
        raw,gate=syn.drive(x,return_transmission_gate=True);direct=raw.clamp_min(0.)*4.
        with threshold_scope(core,mode,cue_plan=plan) as scope:
            applied=start_ff(col,direct,exclusive=True,x=x,gate=gate,raw=raw)
            assert applied is direct
            z=torch.zeros_like(applied);record_basal(col,applied,z,z);out=p.step(applied,z,z)
        assert current_threshold_scope() is None
        row=scope.rows[0];q=row["cue"]
        assert q["dendritic"]["pre_v_d"]==past
        assert q["delta_mv"][2:4]==[0.,0.]
        assert row["theta"]==out.theta_eff.flatten().tolist()
        assert row["spikes"]==out.s.bool().flatten().tolist()
        if mode in DENDRITIC_MODES:
            assert q["requested"]==q["dendritic"]["candidates"][mode]
        results[mode]=row
    passive,instant,moved,diffuse=(results[m]["cue"] for m in ("observe",*DENDRITIC_MODES))
    assert passive["actual_l1_mv"]==0.
    assert instant["support_share"]==moved["support_share"]==diffuse["support_share"]
    assert moved["dendritic"]["reallocated_l1_mv"]>0
    assert moved["requested"][0]<instant["requested"][0] and moved["requested"][1]>instant["requested"][1]
    assert moved["requested"][4]==0. and diffuse["requested"][4]>0.
    assert moved["requested_l1_mv"]==pytest.approx(instant["requested_l1_mv"],abs=1e-10)
    assert diffuse["requested_l1_mv"]==pytest.approx(instant["requested_l1_mv"],abs=1e-10)
    assert all(r["v_s"]==results["observe"]["v_s"] for r in results.values())
    assert all(torch.equal(v,getattr(syn,n)) for n,v in before.items())
