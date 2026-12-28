"""Actual nonzero earlier-only zone trace vs intentionally cleared dormant input."""
from dataclasses import replace
from unittest.mock import patch
import pytest,torch
from test_night02_mesh_recovery_exposure import native_fixture
from ziwago.organism.trainer_handoff import data_sha256

def actual_dwell():
    c=native_fixture();c.life.cfg.ticks_per_token=2
    col=c.moe_cortex.columns[0]
    col.pyr.refr.zero_();col.w_ff.w_slow.fill_(5);col.w_ff.w_fast.zero_();col.w_ff.mask.fill_(True);col.w_ff.enable_block_sparse=False
    original=type(c.life).tick;calls=[]
    def routed(life,owner,x,**kw):
        kw["route_lock_ids"]=([0,1],[1,2])[len(calls)]
        q=original(life,owner,x,**kw);calls.append(q);return q
    x=torch.ones(64)*.1
    with patch.object(type(c.life),"tick",routed):
        out=c.life.present(c,x,plastic_override=False,hippocampal_learning_override=False)
    assert c.chemistry.tick==2 and [f.tick_id for f in out.zone_event_frames]==[1,2] and set(out.active_expert_ids)=={0,1,2}
    assert int(out.zone_event_frames[0].spikes_by_zone[0].count_nonzero())>0
    assert int(c.moe_cortex.columns[0]._last_s.count_nonzero())==0
    assert torch.equal(out.zone_event_frames[0].spikes_by_zone[0],c.moe_cortex._last_col_spikes[0])
    assert c.moe_cortex.column_last_active_tick[0]==1
    return c,out,x

def test_actual_nonzero_earlier_only_stored_trace():
    c,out,cue=actual_dwell();payload={"query":torch.ones(64),"target_ids":[3],"key":"actual"}
    assert c.life.record_credit(c,cue,out,None,language_episode=payload,store_hippocampus=True)
    traces=c.life.hippo.episodic.episodes[-1][5]["cortical_traces"]
    assert torch.equal(traces[0],out.zone_event_frames[0].spikes_by_zone[0].mean(0))
    assert int(traces[0].count_nonzero())>0 and int(c.moe_cortex.columns[0]._last_s.count_nonzero())==0
    assert c.chemistry.tick==2

@pytest.mark.parametrize("tamper",["last_active_cache","dormant_live","earlier_frame","last_active_tick","dormant_frame"])
def test_nonzero_earlier_only_mutated_evidence_rejected(tamper):
    c,out,cue=actual_dwell();f0,f1=out.zone_event_frames
    if tamper=="last_active_cache":c.moe_cortex._last_col_spikes[0]=c.moe_cortex._last_col_spikes[0]+1.
    elif tamper=="dormant_live":c.moe_cortex.columns[0]._last_s.add_(1.)
    elif tamper=="last_active_tick":c.moe_cortex.column_last_active_tick[0]=2
    elif tamper=="earlier_frame":
        spikes=f0.spikes_by_zone.clone();spikes[0]+=1.;out=replace(out,zone_event_frames=(replace(f0,spikes_by_zone=spikes),f1))
    else:
        spikes=f1.spikes_by_zone.clone();spikes[0]+=1.;out=replace(out,zone_event_frames=(f0,replace(f1,spikes_by_zone=spikes)))
    before=data_sha256(c.export_runtime_state())
    payload={"query":torch.ones(64),"target_ids":[3],"key":"actual"}
    with pytest.raises(ValueError,match="captured physical spikes"):
        c.life.record_credit(c,cue,out,None,language_episode=payload,store_hippocampus=True)
    assert data_sha256(c.export_runtime_state())==before and not c.life.hippo.episodic.episodes
