"""Preserve actual Mesh physical tensor identity before narrowing or device writes."""
import random
import pytest
import torch
import numpy as np
from ziwago.cortex.moe_cortex import CorticalSynapticMesh,MeshChemicalSnapshot,export_runtime_tree
from ziwago.organism.trainer_handoff import data_sha256


def digest(obj): return data_sha256(export_runtime_tree(obj))


def native_mesh():
    m=CorticalSynapticMesh(2,8,seed=41,connections_per_source=2,collect_telemetry=True)
    m.zone_targets[:]=torch.arange(8).view(1,8,1).expand(2,8,2)
    m.recurrent_targets[:]=torch.arange(8).view(8,1).expand(8,2)
    return m


def inputs(batch=2):
    spikes=torch.ones(2,batch,8)
    weights=torch.tensor([.7,.3])
    chem=MeshChemicalSnapshot(1,"awake",{"ne":.3},torch.ones(2,3))
    pred=torch.tensor([.3,.7])
    return spikes,weights,chem,pred


@pytest.mark.parametrize("field",["spikes","weights","zone_state","prediction",
    "zone_connection_weights","recurrent_connection_weights","eligibility",
    "recurrent_eligibility","population_state"])
@pytest.mark.parametrize("imaginary",[2.,float("nan")])
def test_raw_complex_evidence_is_never_recast_as_physical_real_event(field,imaginary):
    m=native_mesh()
    s,w,c,p=inputs()
    def damaged(x):return torch.complex(x,torch.full_like(x,imaginary))
    if field=="spikes":s=damaged(s)
    elif field=="weights":w=damaged(w)
    elif field=="zone_state":
        c=MeshChemicalSnapshot(1,"awake",{"ne":.3},damaged(c.zone_state))
    elif field=="prediction":p=damaged(p)
    else:setattr(m,field,damaged(getattr(m,field)))
    before=digest(m)
    with pytest.raises(ValueError,match="real|tensor"):
        m.integrate(s,w,c,1,capture_eligibility=True,prediction_error_by_zone=p)
    assert digest(m)==before
    assert m.last_tick_id==-1 and m.total_steps==0


@pytest.mark.parametrize("field,corrupt",[
    ("zone_targets","float"),("recurrent_targets","float"),
    ("zone_targets","shape"),("recurrent_targets","shape"),
    ("zone_connection_weights","shape"),("recurrent_connection_weights","shape"),
    ("eligibility","shape"),("recurrent_eligibility","shape")])
def test_malformed_map_geometry_rejected_before_batched_state_reset(field,corrupt):
    m=native_mesh();s,w,c,p=inputs(batch=2)
    x=getattr(m,field)
    setattr(m,field,x.float()+.1 if corrupt=="float" else x[..., :1])
    before=digest(m)
    with pytest.raises(ValueError,match="map|shape|indices"):
        m.integrate(s,w,c,1,capture_eligibility=True,prediction_error_by_zone=p)
    assert digest(m)==before
    assert tuple(m.population_state.shape)==(1,8)


def test_finite_NE_level_and_reference_equal_at_extreme_ranges_are_neutral():
    m=native_mesh();s,w,_,p=inputs()
    c=MeshChemicalSnapshot(1,"awake",{"ne":1.5e308},torch.ones(2,3),
                           reference_state={"ne":1.5e308})
    out=m.integrate(s,w,c,1,capture_eligibility=True,prediction_error_by_zone=p)
    assert torch.equal(out.ne_surprise_gain_by_zone,torch.ones_like(p))
    assert m.last_tick_id==1


@pytest.mark.parametrize("dtype",[torch.bool,torch.int64,torch.float16,torch.bfloat16,torch.float32,torch.float64])
def test_existing_real_physical_spikes_admission_unchanged(dtype):
    a=native_mesh();b=native_mesh()
    s,w,c,p=inputs()
    s[0,:,::2]=0
    x=a.integrate(s.to(dtype),w,c,1,capture_eligibility=True,prediction_error_by_zone=p)
    y=b.integrate(s,w,c,1,capture_eligibility=True,prediction_error_by_zone=p)
    assert digest(x)==digest(y) and digest(a)==digest(b)


def test_mesh_telemetry_receipt_does_not_alias_owner():
    m=native_mesh();s,w,c,p=inputs()
    out=m.integrate(s,w,c,1,prediction_error_by_zone=p)
    before=digest(m)
    expected=dict(m.last_telemetry)
    out.telemetry["output_pattern_norm"]=-100.
    out.telemetry["fake_owner_field"]=2.
    assert m.last_telemetry==expected
    assert digest(m)==before


def parity_receipts():
    from test_v19_spiking_language import tiny_core
    from ziwago.organism.integrated import IntegrationConfig
    rows=[]
    g=torch.Generator().manual_seed(307)
    m=native_mesh()
    for i,batch in enumerate((1,1,3,3,1,4,4,1),start=1):
        s=(torch.rand(2,batch,8,generator=g)<.3).float()
        w=torch.rand(2,generator=g)
        c=MeshChemicalSnapshot(i,"awake",{"ne":.3+i*.05,"ach":.4},
                                torch.rand(2,3,generator=g))
        p=torch.rand(2,generator=g)
        out=m.integrate(s,w,c,i,capture_eligibility=bool(i%2),prediction_error_by_zone=p)
        rows.append(dict(owner="mesh",tick=i,raw=digest(out),state=digest(m)))
    for plastic in (False,True):
        random.seed(41);np.random.seed(41);torch.manual_seed(41)
        c=tiny_core()
        c.enable_integrated_organism(IntegrationConfig(ticks_per_token=2))
        c.life.training_active=plastic
        for i in range(8):
            out=c.life.tick(c,torch.rand(64,generator=g)*.2,token_event=bool(i%2))
            rows.append(dict(owner="native",plastic=plastic,tick=c.chemistry.tick,
                             state=data_sha256(c.export_runtime_state()),raw=digest(out)))
    return rows

if __name__=="__main__":
    import json
    print(json.dumps(parity_receipts(),sort_keys=True,separators=(",",":")))
