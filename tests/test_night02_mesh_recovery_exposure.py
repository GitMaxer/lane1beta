"""Native full-window recovery must conserve exposed zone identities.

A controlled route lock chooses each actual Cortex event path. No frame or
spike is mocked; initial local refractory state guarantees the first silent
window, and a real FF drive in the third zone gives the second window a
positive native event.
"""
from unittest.mock import patch
import random
import numpy as np
import torch
import pytest
from test_v19_spiking_language import (
    tiny_core, SparselyGatedCorticalMoE, SpikingLanguageLoop,
    OrganismPhysiology, SONReflectiveColumn,
)
from ziwago.organism.integrated import IntegrationConfig
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.cortex.moe_cortex import export_runtime_tree


def native_fixture(full=True):
    random.seed(19); np.random.seed(19); torch.manual_seed(19)
    core=tiny_core()
    core.moe_cortex=SparselyGatedCorticalMoE(3,32,64,seed=19,collect_telemetry=True)
    for col in core.moe_cortex.columns:
        col.pyr.cfg.stochastic=False
        col.pyr.cfg.c_m=.1
    core.chemistry=OrganismPhysiology(3)
    core.son_column=SONReflectiveColumn(n_son_neurons=32,n_observed_columns=3,d_vec=64,seed=19)
    core.spiking_language_loop=SpikingLanguageLoop(core.moe_cortex,seed=20)
    core.enable_integrated_organism(IntegrationConfig(ticks_per_token=1,language_full_window=full))
    # Native physical state ensures refractory silence, not a supplied fake mask.
    for col in core.moe_cortex.columns[:2]:
        col.pyr.refr.fill_(100)
    # Actual third-zone FF path gives the second window a strong cue.
    col=core.moe_cortex.columns[2]
    col.w_ff.w_slow.fill_(5); col.w_ff.w_fast.zero_(); col.w_ff.mask.fill_(True)
    col.w_ff.enable_block_sparse=False
    core.moe_cortex.capture_zone_afferents=True
    return core


def route_windows(core, routes, *, cortical_learning=False):
    original=type(core.life).present
    calls=[]
    onsets=[]
    def routed(life,owner,x,**kw):
        assert len(calls)<len(routes)
        kw['route_lock_ids']=list(routes[len(calls)])
        onsets.append(kw.get('token_event_at_start',True))
        out=original(life,owner,x,**kw)
        calls.append(out)
        return out
    x=torch.ones(64)*.1
    with patch.object(type(core.life),'present',routed):
        out=core._present_language_window(
            x,concepts=None,cortical_learning=cortical_learning,
            hippocampal_learning=False,dwell_value_signal=None,min_dwell=1,
            extra_windows=len(routes)-1)
    return out,calls,onsets,x


@pytest.mark.parametrize("plastic",[False,True])
def test_full_recovery_conserves_exposed_ids_and_admits_native_replay(plastic):
    c=native_fixture();out,calls,onsets,x=route_windows(c,([0,1],[1,2]),cortical_learning=plastic)
    assert onsets==[True,False] and c.chemistry.tick==2
    assert [f.tick_id for f in out.zone_event_frames]==[1,2]
    f0,f1=out.zone_event_frames
    assert set(f0.active_zone_ids)=={0,1} and set(f1.active_zone_ids)=={1,2}
    assert f0.spikes_by_zone.count_nonzero()==0 and (f1.mesh_final_source>=0).any()
    assert all((f.mesh_zonal_eligibility is not None)==plastic for f in (f0,f1))
    assert all((f.mesh_recurrent_eligibility is not None)==plastic for f in (f0,f1))
    assert out.active_expert_ids==[0,1,2]
    assert out.active_expert_names==[col.name for col in c.moe_cortex.columns]
    assert torch.equal(out.gating_weights,(calls[0].gating_weights+calls[1].gating_weights)/2)
    assert torch.equal(out.combined_spikes,(f0.mesh_activity+f1.mesh_activity)/2)
    assert torch.equal(out.zone_spikes,f1.spikes_by_zone)  # instantaneous field unchanged
    assert out.dwell_telemetry['actual_ticks']==2 and out.spike_count_window.shape[0]==2
    before=len(c.life.replay)
    c.life.record_credit(c,x,out,.3)
    assert len(c.life.replay)==before+1
    rows=c.life.replay[-1]['columns']
    assert [row['id'] for row in rows]==[0,1,2]
    # Each zone's last active physical afferent, including earlier-only zone0.
    expected={0:f0.zone_afferents[0],1:f1.zone_afferents[1],2:f1.zone_afferents[2]}
    for row in rows:
        assert torch.equal(row['pre'],expected[row['id']].flatten())


def test_legacy_recovery_still_retains_last_window_only():
    c=native_fixture(full=False);out,calls,onsets,_=route_windows(c,([0,1],[1,2]))
    assert onsets==[True,False]
    assert [f.tick_id for f in out.zone_event_frames]==[2]
    assert out.active_expert_ids==calls[-1].active_expert_ids==[1,2]
    assert out.active_expert_names==calls[-1].active_expert_names
    assert out.dwell_telemetry['recovery_total_ticks']==2


def test_full_recovery_same_route_does_not_duplicate_exposed_zones():
    c=native_fixture();out,_,onsets,_=route_windows(c,([0,1],[0,1]))
    assert onsets==[True,False]
    assert out.active_expert_ids==[0,1]
    assert out.active_expert_names==[col.name for col in c.moe_cortex.columns[:2]]
    assert [f.tick_id for f in out.zone_event_frames]==[1,2]
    assert all(f.spikes_by_zone.count_nonzero()==0 for f in out.zone_event_frames)


def receipt(full=True):
    """Independent parity receipt excluding the specifically corrected ID fields."""
    c=native_fixture(full);out,calls,onsets,_=route_windows(c,([0,1],[1,2]))
    r=export_runtime_tree(out)
    attrs=r['attributes'];attrs.pop('active_expert_ids');attrs.pop('active_expert_names')
    return dict(runtime=data_sha256(c.export_runtime_state()),output=data_sha256(r),
                windows=[data_sha256(export_runtime_tree(w)) for w in calls],
                onsets=onsets,ids=out.active_expert_ids,
                tick_ids=[f.tick_id for f in out.zone_event_frames])


if __name__=='__main__':
    import json
    print(json.dumps({str(full):receipt(full) for full in (True,False)},sort_keys=True))
