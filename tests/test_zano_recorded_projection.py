"""Actual native Mesh/Flat controls for a detached raw-projection cache."""
import pytest
import torch

from ziwago.cortex.moe_cortex import CorticalSynapticMesh,MeshChemicalSnapshot
from ziwago.organism.trainer_handoff import data_sha256
from tools.probes.zano_research_criticality_b0481df.recorded_projection import Recorder
from nightlab_native_fixtures import owner as flat_owner


@pytest.fixture(autouse=True)
def one_thread():
    before=torch.get_num_threads();torch.set_num_threads(1)
    try:yield
    finally:torch.set_num_threads(before)


def test_native_dirty_zone_control_real_changing_chemistry():
    owner=CorticalSynapticMesh(4,8,seed=131,connections_per_source=2,collect_telemetry=True)
    # Duplicate and nonuniform native contacts; signed zero input change
    # must be observed even if projected numeric value does not change.
    owner.zone_targets[0,:,1]=owner.zone_targets[0,:,0]
    owner.zone_connection_weights[1,:,0]=.25
    owner.zone_connection_weights[1,:,1]=.75
    x=torch.zeros(4,1,8)
    x[0,0,1]=1.
    d=x.clone();d[2,0,0]=-0.
    p=d.clone();p[1,0,2]=.7
    rec=Recorder(owner,8)
    with rec.capture():
        for tick,spikes in enumerate((x,x,d,p,p,p)):
            chemistry=MeshChemicalSnapshot(tick,"awake",{"ne":.1+tick*.2,"ach":.4+.1*tick,"p_release":.9},
                torch.tensor([[.8,.01*tick,.1],[.6,.02,.1],[.9,0.,0.],[1.,0.,0.]]),{"ne":.3})
            owner.integrate(spikes,torch.tensor([1.,.8,.2,.1]),chemistry,tick,
                            capture_eligibility=bool(tick%2),prediction_error_by_zone=torch.full((4,),.3))
    r=rec.report()
    assert r["ticks"]==6 and r["segments"]==1 and r["held_adjacent"]==0
    assert r["rows"][0]["dirty_by_tick"]==[4,0,1,1,0,0]
    assert r["projected_rows"]==6 and r["native_projected_rows"]==24
    assert r["neutral_ne_false_ticks"]>0
    assert r["effective_field_held_adjacent"]==0 and r["raw_all_zone_spikes_held_adjacent"]==3
    assert "integrate" not in vars(owner)


def test_actual_native_flat_generation_records_no_assumed_hold():
    core=flat_owner(23)
    try:
        anchor=data_sha256(core.export_runtime_state())
        with core.evaluation_context(strict_content=True):
            mesh=core.moe_cortex.synaptic_mesh
            rec=Recorder(mesh,128,read_only_core=core)
            with rec.capture():
                result=core.pure_neural_generate_response("alpha gives beta query agent",max_tokens=2)
            assert result["main_beam_entered"]
            r=rec.report()
            assert r["ticks"]>0 and r["capture_completed"]
            assert r["native_projected_rows"]==r["ticks"]*mesh.n_zones
            assert 0<r["projected_rows"]<=r["native_projected_rows"]
            assert r["full_native_frames_and_owner_exact"]
            assert "integrate" not in vars(mesh)
        assert data_sha256(core.export_runtime_state())==anchor
    finally:core.close()


def test_recorded_explicit_graph_change_splits_and_exception_removes_observer():
    owner=CorticalSynapticMesh(2,8,seed=17,connections_per_source=2)
    rec=Recorder(owner,3)
    x=torch.ones(2,1,8);weights=torch.ones(2)
    with pytest.raises(RuntimeError,match="tick cap"):
        with rec.capture():
            owner.integrate(x,weights,None,0)
            owner.zone_targets[0,0,0]=(int(owner.zone_targets[0,0,0])+1)%8
            owner.integrate(x,weights,None,1)
            owner.integrate(x,weights,None,2)
            owner.integrate(x,weights,None,3)
    assert "integrate" not in vars(owner)
    r=rec.report()
    assert r["segments"]==2 and not r["capture_completed"]
    assert r["rows"][0]["dirty_by_tick"]==[2]
    assert r["rows"][1]["dirty_by_tick"]==[2,0]
    assert r["full_native_frames_and_owner_exact"]


def test_native_failure_at_new_segment_keeps_only_completed_prefix():
    owner=CorticalSynapticMesh(2,8,seed=19,connections_per_source=2)
    rec=Recorder(owner,4)
    x=torch.ones(2,1,8);weights=torch.ones(2)
    with pytest.raises(ValueError,match="share a tick"):
        with rec.capture():
            owner.integrate(x,weights,None,0)
            owner.zone_targets[0,0,0]=(int(owner.zone_targets[0,0,0])+1)%8
            wrong=MeshChemicalSnapshot(9,"awake",{},torch.zeros(2,3))
            owner.integrate(x,weights,wrong,1)
    r=rec.report()
    assert r["ticks"]==1 and r["segments"]==1 and not r["capture_completed"]
    assert "integrate" not in vars(owner)


def test_recorded_payload_guard_rejects_before_native_call(monkeypatch):
    from tools.probes.zano_research_criticality_b0481df import recorded_projection as rp
    owner=CorticalSynapticMesh(2,8,seed=19,connections_per_source=2)
    monkeypatch.setattr(rp,"_MAX_RETAINED_TENSOR_BYTES",1)
    rec=Recorder(owner,4)
    with pytest.raises(RuntimeError,match="payload cap"):
        with rec.capture():
            owner.integrate(torch.ones(2,1,8),torch.ones(2),None,0)
    assert owner.last_tick_id==-1 and owner.total_steps==0
    assert "integrate" not in vars(owner)
