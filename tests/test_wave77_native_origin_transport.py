"""Wave77 real FF native clock, paired reference continuity and live comparator."""
import copy
import pytest
import torch
from test_wave74_native_cue_excitability import _run
from test_wave76_native_origin_cue import _seeded_fixture
from test_trace_first_trainer import tiny
from test_wave45_native_memory_resilience import isolate_fixture_rng


def test_native_primary(request,tmp_path): _run(_seeded_fixture(request,190020),tmp_path,False,transported=True)
def test_native_replication(request,tmp_path): _run(_seeded_fixture(request,290030),tmp_path,True,transported=True)


def _fixture(mode,sign,decay=.999998):
    from types import SimpleNamespace as NS
    from ziwago.config import USSynapseCfg,USNeuronCfg
    from ziwago.core.synapse import GenesisSynapse,SCAFFOLD_PLASTIC
    from ziwago.core.neuron import USNeuronPool
    from ziwago.scco.replay_qualification import qualified_capture
    from ziwago.scco.compartment_journal import CompartmentReplayJournal
    from ziwago.organism.replay_clearance import ClearancePlan
    from ziwago.organism.replay_excitability import ReplayCuePlan
    syn=GenesisSynapse(4,5,USSynapseCfg(density=1.,sign=sign,decay=decay))
    sgn=1. if sign=="exc" else -1.
    syn.w_slow.fill_(.25*sgn);syn.w_fast.fill_(.1*sgn);syn.tag.fill_(1.)
    syn.externally_clocked=True
    syn.enable_scaffold=mode=="scaffold"
    if mode=="scalar":
        syn.pinned_block_mask=None
    else:
        syn.pinned_block_mask=torch.zeros_like(syn.mask)
        syn.pinned_block_mask[4,3]=True
    if mode=="scaffold":syn.scaffold_state.fill_(SCAFFOLD_PLASTIC)
    p=USNeuronPool(5,USNeuronCfg(stochastic=False));p.reset_state(1)
    col=NS(w_ff=syn,pyr=p)
    core=NS(learning_enabled=True,life=NS(learning_enabled=True,training_active=False),
        moe_cortex=NS(columns=[col]),chemistry=NS(tick=10,phase="awake",is_awake=True))
    j=CompartmentReplayJournal(core,max_cells=64,track_presentations=True)
    mask=torch.zeros_like(syn.mask);mask[0,0]=mask[1,0]=True
    def capture(s,c,f,return_stats=True):
        return qualified_capture(s,c,f,return_stats=return_stats,contact_mask=mask,tag_reserve=.25)
    j.capture(0,syn,torch.ones(4),.25,capture,cohort="fresh",post_mask=mask,tick=10,presentation_id="lesson")
    clearance=ClearancePlan(j,4)
    plan=ReplayCuePlan(clearance,origin_journal=j)
    assert plan.receipt["origin"]["qualified_contacts"]==2
    return core,col,j,clearance,plan


def _tick(core,syn,scope):
    from ziwago.organism.retention_aging import before_aging,after_aging,commit_clearance
    core.chemistry.tick+=1
    r,d=before_aging(syn,clock_tick=core.chemistry.tick,dt_ms=1.,decay_weights=False,
        plasticity_enabled=False,pre_active=False)
    syn.advance_time(dt=1.,decay_weights=d,plasticity_enabled=False,spend_resource=True,pre_active=False)
    commit_clearance(r,syn);after_aging(r,syn)
    return r[0]


@pytest.mark.parametrize("mode",["scalar","protected","scaffold"])
@pytest.mark.parametrize("sign",["exc","inh"])
def test_native_dual_clock_transport(mode,sign):
    from ziwago.organism.origin_transport import SlowOriginTransport,clock_match
    from ziwago.organism.retention_aging import aging_scope,current_aging_scope
    from ziwago.organism.threshold_recall import threshold_scope,start_ff,record_basal
    from tools.probes.autonomous_aging import _pairs,_reverse
    core,col,j,clearance,plan=_fixture(mode,sign);syn=col.w_ff;p=col.pyr
    source={n:getattr(syn,n).clone() for n in ("w_slow","w_fast","tag","eligibility")}
    pairs=_pairs(j);receipts=[]
    for reverse in (False,True):
        for n,v in source.items():getattr(syn,n).copy_(v)
        core.chemistry.tick=clearance.start_tick
        if mode!="scalar":syn.pinned_block_mask[1,0]=False
        if reverse:_reverse(core,pairs)
        transport=SlowOriginTransport(plan.origin_plan,clearance)
        with aging_scope(core,"selective_ff",ticks=4,clearance_plan=clearance,origin_transport=transport) as scope:
            for i in range(4):
                if mode!="scalar" and i==1:syn.pinned_block_mask[1,0]=True
                row=_tick(core,syn,scope)
                assert row["origin_protection_mode"]==mode
                assert row["origin_transport"]["unrecognized"]==0
        assert current_aging_scope() is None
        bound,receipt=transport.seal();receipts.append(receipt)
        assert receipt["intact"]==(0 if reverse else 2)
        assert receipt["reversed"]==(2 if reverse else 0)
        assert receipt["qualified_distinct"]==2 and receipt["unrecognized"]==receipt["collapsed"]==0
        with pytest.raises(RuntimeError,match="incomplete"):
            transport.seal()
        _,_,a,b,_=bound.entries[id(syn)]
        _,_,old_a,old_b,_=plan.origin_plan.entries[id(syn)]
        assert not torch.equal(a,old_a) and not torch.equal(b,old_b)
        assert torch.equal(syn.w_slow[clearance.columns[id(syn)][2]],b if reverse else a)
        # Actual comparator: transported certification survives decay, yet
        # reversal suppresses origin dose despite normal live input.
        core._evaluation_depth=1;core.learning_enabled=core.life.learning_enabled=False;syn.learning_enabled=False
        read=copy.copy(plan);read.origin_plan=bound
        snapshots={n:getattr(syn,n).clone() for n in ("w_slow","w_fast","tag","eligibility")}
        p.reset_state(1);x=torch.ones((1,4))
        raw,gate=syn.drive(x,return_transmission_gate=True);direct=raw.clamp_min(0.)*4.
        with threshold_scope(core,"cue_origin_pool",cue_plan=read) as ts:
            applied=start_ff(col,direct,exclusive=True,x=x,gate=gate,raw=raw)
            z=torch.zeros_like(applied);record_basal(col,applied,z,z);out=p.step(applied,z,z)
        q=ts.rows[0]["cue"]
        assert q["origin"]["retained_contacts"]==(0 if reverse else 2)
        assert q["origin"]["reversed_contacts"]==(2 if reverse else 0)
        if not reverse and sign=="exc":assert q["actual_l1_mv"]>0
        else:assert q["actual_l1_mv"]==0
        if mode!="scalar":assert q["requested"][1]==0
        assert ts.rows[0]["theta"]==out.theta_eff.flatten().tolist()
        assert all(torch.equal(v,getattr(syn,n)) for n,v in snapshots.items())
        core._evaluation_depth=0;core.learning_enabled=core.life.learning_enabled=True;syn.learning_enabled=True
    assert clock_match(*receipts)


def test_native_unexplained_drift_never_reanchors():
    from ziwago.organism.origin_transport import SlowOriginTransport
    from ziwago.organism.retention_aging import aging_scope
    core,col,j,clearance,plan=_fixture("scalar","exc");syn=col.w_ff
    transport=SlowOriginTransport(plan.origin_plan,clearance)
    with aging_scope(core,"selective_ff",ticks=4,clearance_plan=clearance,origin_transport=transport) as scope:
        _tick(core,syn,scope)
        syn.w_slow[0,0]+=.001  # fixture: unattributed write BETWEEN native clocks
        _tick(core,syn,scope)
        # Even if the numeric value is restored later, continuity remains lost.
        syn.w_slow[0,0]=transport.states[id(syn)]["a"][0]
        _tick(core,syn,scope);_tick(core,syn,scope)
    bound,r=transport.seal()
    assert r["unrecognized"]==1 and r["intact"]==1
    assert r["drift_contact_calls"]==3
    assert bound.transport_valid[id(syn)][0].tolist()==[False,True]


def test_native_collapsed_references_abstain():
    from ziwago.organism.origin_transport import SlowOriginTransport
    from ziwago.organism.retention_aging import aging_scope
    core,col,j,clearance,plan=_fixture("scalar","exc",decay=0.);syn=col.w_ff
    transport=SlowOriginTransport(plan.origin_plan,clearance)
    with aging_scope(core,"selective_ff",ticks=4,clearance_plan=clearance,origin_transport=transport) as scope:
        for i in range(4):_tick(core,syn,scope)
    bound,r=transport.seal()
    assert r["collapsed"]==2 and r["aged_contrast_l1"]==0 and r["qualified_distinct"]==0
    assert r["collapsed_contact_calls"]==8
    assert not bool(bound.transport_valid[id(syn)][0].any())
    assert not bool(bound.transport_valid[id(syn)][1].any())
