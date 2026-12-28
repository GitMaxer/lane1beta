"""Actual route reacquisition and continued dormancy restores latest frame."""
from unittest.mock import patch
import torch
from test_night02_mesh_recovery_exposure import native_fixture
from ziwago.organism.trainer_handoff import data_sha256

def test_actual_route_reacquisition_and_restore():
    c=native_fixture();c.life.cfg.ticks_per_token=5
    col=c.moe_cortex.columns[0]
    col.pyr.refr.zero_();col.w_ff.w_slow.fill_(5);col.w_ff.w_fast.zero_();col.w_ff.mask.fill_(True);col.w_ff.enable_block_sparse=False
    routes=([0,1],[1,2],[1,2],[0,2],[1,2])
    original=type(c.life).tick;calls=[];snap=[]
    def routed(life,owner,x,**kw):
        kw["route_lock_ids"]=routes[len(calls)]
        q=original(life,owner,x,**kw);calls.append(q)
        snap.append((int(c.moe_cortex.column_last_active_tick[0]),c.moe_cortex._last_col_spikes[0].clone(),col._last_s.clone()))
        return q
    x=torch.ones(64)*.1
    with patch.object(type(c.life),"tick",routed):
        out=c.life.present(c,x,plastic_override=False,hippocampal_learning_override=False)
    assert c.chemistry.tick==5 and len(out.zone_event_frames)==5
    assert [a[0] for a in snap]==[1,1,1,4,4]
    assert all(int(snap[i][2].count_nonzero())==0 for i in (1,2,4))
    assert torch.equal(snap[0][1],snap[1][1]) and torch.equal(snap[1][1],snap[2][1])
    assert torch.equal(snap[3][1],snap[4][1]) and torch.equal(snap[3][1],out.zone_event_frames[3].spikes_by_zone[0])
    state=c.export_runtime_state();digest=data_sha256(state)
    c.load_runtime_state(state,remove_missing_attributes=True)
    assert data_sha256(c.export_runtime_state())==digest
    assert c.moe_cortex.column_last_active_tick[0]==4
    assert torch.equal(c.moe_cortex._last_col_spikes[0],out.zone_event_frames[3].spikes_by_zone[0])
    p={"query":torch.ones(64),"target_ids":[3],"key":"reacquired"}
    assert c.life.record_credit(c,x,out,None,language_episode=p,store_hippocampus=True)
    actual=c.life.hippo.episodic.episodes[-1][5]["cortical_traces"][0]
    assert torch.equal(actual,out.zone_event_frames[3].spikes_by_zone[0].mean(0))
    assert int(c.moe_cortex.columns[0]._last_s.count_nonzero())==0
    assert c.chemistry.tick==5
