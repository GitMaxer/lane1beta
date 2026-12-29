"""Wave76 exact native provenance and same-dose episodic competition."""
import pytest
import random
import numpy as np
import torch
from test_wave74_native_cue_excitability import _run
from test_trace_first_trainer import tiny
from test_wave45_native_memory_resilience import isolate_fixture_rng


def _seeded_fixture(request,seed):
    # Seed *before* constructing the actual tiny Flat runtime. Prior fixture
    # only restored global RNG afterwards, leaving initial host draws variable.
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    torch.set_num_threads(1)
    return request.getfixturevalue("tiny")


def test_native_primary(request,tmp_path): _run(_seeded_fixture(request,190020),tmp_path,False,origin=True)
def test_native_replication(request,tmp_path): _run(_seeded_fixture(request,290030),tmp_path,True,origin=True)


def test_native_competition_budget_and_tie():
    from ziwago.organism.replay_origin_cue import proposals,ORIGIN_MODES
    # sample 0 prefers episode 0, sample 1 ties, sample 2 is empty.
    shares=torch.tensor([[[.6,0.,0.],[0.,.2,0.]],[[.3,0.,0.],[0.,.3,0.]],[[0.,0.,0.],[0.,0.,0.]]])
    direct=torch.ones((3,3));eligible=torch.ones_like(direct,dtype=torch.bool)
    out,info=proposals(shares,direct,eligible)
    a,b,c=(out[k] for k in ORIGIN_MODES)
    assert info["winner_index"].tolist()==[0,-1,-1]
    assert info["confidence"][0]>0
    assert b[0,0]>0 and b[0,1]==0 and c[0,1]>0
    assert bool((b[1:]==0).all() and (c[1:]==0).all())
    assert a[1,0]>0
    assert torch.allclose(b.sum(1),c.sum(1),rtol=0.,atol=1e-10)
    eligible[0,0]=False
    _,info=proposals(shares,direct,eligible)
    assert info["winner_index"][0]==1
    empty,info=proposals(shares[:,:0],direct,eligible)
    assert all(not bool(v.count_nonzero()) for v in empty.values())
    assert info["winner_index"].tolist()==[-1,-1,-1]


@pytest.mark.parametrize("sparse",[False,True])
def test_native_live_slow_provenance(sparse):
    from types import SimpleNamespace as NS
    from ziwago.config import USSynapseCfg,USNeuronCfg
    from ziwago.core.synapse import GenesisSynapse
    from ziwago.core.neuron import USNeuronPool
    from ziwago.scco.replay_qualification import qualified_capture
    from ziwago.scco.compartment_journal import CompartmentReplayJournal
    from ziwago.organism.replay_clearance import ClearancePlan
    from ziwago.organism.replay_excitability import ReplayCuePlan
    from ziwago.organism.replay_origin_cue import ORIGIN_MODES
    from ziwago.organism.threshold_recall import threshold_scope,start_ff,record_basal,current_threshold_scope
    syn=GenesisSynapse(4,5,USSynapseCfg(density=1.,sign="exc"))
    syn.w_slow.fill_(.25);syn.w_fast.fill_(.1);syn.tag.fill_(1.)
    syn.enable_block_sparse=sparse
    p=USNeuronPool(5,USNeuronCfg(stochastic=False));p.reset_state(1)
    col=NS(w_ff=syn,pyr=p)
    core=NS(learning_enabled=True,life=NS(learning_enabled=True,training_active=False),
        moe_cortex=NS(columns=[col]),chemistry=NS(tick=10,phase="awake",is_awake=True))
    j=CompartmentReplayJournal(core,max_cells=100,track_presentations=True)
    mask1=torch.zeros_like(syn.mask);mask1[0,0]=mask1[1,0]=True
    mask2=torch.zeros_like(syn.mask);mask2[2,0]=True
    save=(syn.w_slow.clone(),syn.w_fast.clone())
    for i,mask in enumerate((mask1,mask2)):
        def capture(s,c,f,return_stats=True):
            return qualified_capture(s,c,f,return_stats=return_stats,contact_mask=mask,tag_reserve=.25)
        r=j.capture(0,syn,torch.ones(4),.25,capture,cohort="fresh",post_mask=mask,tick=10,presentation_id=f"ep{i}")
        assert r["matching_synapses"]==int(mask.sum())
    plan=ReplayCuePlan(ClearancePlan(j,512),origin_journal=j)
    assert j.presentation_cells==3
    assert plan.receipt["origin"]["qualified_contacts"]==3
    assert plan.receipt["origin"]["unique_presentations"]==2
    core._evaluation_depth=1;core.learning_enabled=core.life.learning_enabled=False
    syn.learning_enabled=False
    intact=(syn.w_slow.clone(),syn.w_fast.clone())
    x=torch.tensor([[1.,0.,0.,0.]])
    def step(mode):
        p.reset_state(1)
        raw,gate=syn.drive(x,return_transmission_gate=True);direct=raw.clamp_min(0.)*4.
        with threshold_scope(core,mode,cue_plan=plan) as scope:
            applied=start_ff(col,direct,exclusive=True,x=x,gate=gate,raw=raw)
            assert applied is direct
            z=torch.zeros_like(direct);record_basal(col,applied,z,z);out=p.step(applied,z,z)
        assert current_threshold_scope() is None
        row=scope.rows[0]
        assert row["theta"]==out.theta_eff.flatten().tolist()
        assert row["spikes"]==out.s.bool().flatten().tolist()
        return row
    a,b,c=(step(mode)["cue"] for mode in ORIGIN_MODES)
    assert a["origin"]["retained_contacts"]==3 and a["origin"]["origin_positive_term_l1"]>0
    assert a["origin"]["winner_index"]==[0]
    assert b["requested"][0]>0 and b["requested"][2]==0 and c["requested"][2]>0
    assert b["requested_l1_mv"]==pytest.approx(c["requested_l1_mv"],abs=1e-10)
    assert torch.equal(syn.w_slow,intact[0]) and torch.equal(syn.w_fast,intact[1])
    # Full-pair reversal matches old slow endpoint; no origin evidence even
    # while the original fixed support still transmits positive live FF.
    syn.w_slow.copy_(save[0]);syn.w_fast.copy_(save[1])
    for mode in ORIGIN_MODES:
        q=step(mode)["cue"]
        assert q["origin"]["reversed_contacts"]==3
        assert q["positive_contact_term_l1"]>0 and q["origin"]["origin_positive_term_l1"]==0
        assert q["actual_l1_mv"]==0 and q["origin"]["winner_index"]==[-1]
    # Unsupported drift is not extrapolated. Restore intact first, then
    # perturb one slow cell (fixture only) to neither certified endpoint.
    syn.w_slow.copy_(intact[0]);syn.w_fast.copy_(intact[1])
    syn.w_slow[0,0]+=.001
    q=step("cue_origin_pool")["cue"]
    assert q["origin"]["unrecognized_contacts"]==1 and q["requested"][0]==0.
    # Current pin removes live contribution from a previously certified cell.
    syn.pinned_block_mask=mask2.clone()
    q=step("cue_origin_pool")["cue"]
    assert q["requested"][2]==0.


def test_native_mixed_presentation_partition():
    from types import SimpleNamespace as NS
    from ziwago.config import USSynapseCfg,USNeuronCfg
    from ziwago.core.synapse import GenesisSynapse
    from ziwago.core.neuron import USNeuronPool
    from ziwago.scco.replay_qualification import qualified_capture
    from ziwago.scco.compartment_journal import CompartmentReplayJournal
    from ziwago.organism.replay_clearance import ClearancePlan
    from ziwago.organism.replay_origin_cue import EpisodeOriginPlan
    syn=GenesisSynapse(2,2,USSynapseCfg(density=1.,sign="exc"))
    syn.w_slow.fill_(.25);syn.w_fast.fill_(.1);syn.tag.fill_(1.)
    p=USNeuronPool(2,USNeuronCfg(stochastic=False))
    core=NS(learning_enabled=True,life=NS(learning_enabled=True,training_active=False),
        moe_cortex=NS(columns=[NS(w_ff=syn,pyr=p)]),chemistry=NS(tick=10,phase="awake",is_awake=True))
    j=CompartmentReplayJournal(core,max_cells=64,track_presentations=True)
    mask=torch.zeros_like(syn.mask);mask[0,0]=True
    for cohort,pid in (("fresh","a"),("fresh","b"),("carried",None)):
        def capture(s,c,f,return_stats=True):
            return qualified_capture(s,c,f,return_stats=return_stats,contact_mask=mask,tag_reserve=.25)
        r=j.capture(0,syn,torch.ones(2),.2,capture,cohort=cohort,post_mask=mask if cohort=="fresh" else None,
                    tick=10,presentation_id=pid)
        assert r["matching_synapses"]==1
    plan=EpisodeOriginPlan(ClearancePlan(j,512),j)
    row,=plan.receipt["columns"]
    assert row["shared_qualified_contacts"]==row["mixed_qualified_contacts"]==1
    _,_,after,first,parts=plan.entries[id(syn)]
    assert parts.shape==(2,1) and bool((parts>0).all())
    total=(after.double()-first.double()).abs()
    fresh=j.fast[0]["by_origin"]["fresh_post"]["slow"][mask].abs()
    assert torch.allclose(parts.sum(0),fresh/total,rtol=0.,atol=1e-12)
    assert bool((parts.sum(0)<1.).all())
    # Corrupted per-episode receipt may not silently change attribution.
    c,pid,i,d=j.presentation_writes[0]
    j.presentation_writes[0]=(c,pid,i,d+.001)
    with pytest.raises(RuntimeError,match="incomplete actual presentation"):
        EpisodeOriginPlan(ClearancePlan(j,512),j)
