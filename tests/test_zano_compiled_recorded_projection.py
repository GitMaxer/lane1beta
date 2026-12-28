"""Private strict C ingredient; actual native raw/frame/owner exactness."""
from copy import deepcopy
import pytest
import torch

from ziwago.cortex.moe_cortex import CorticalSynapticMesh,MeshChemicalSnapshot
from tools.probes.zano_research_criticality_b0481df.recorded_projection import Recorder,_same
from tools.probes.zano_research_criticality_b0481df.compiled_recorded_projection import (
    KernelUnavailable,qualify_compiled,qualified_kernel,_Compiled)


@pytest.fixture(autouse=True)
def one_thread():
    before=torch.get_num_threads();torch.set_num_threads(1)
    yield
    torch.set_num_threads(before)


def _qualify(rec):
    try:
        return qualify_compiled(rec.segments,repeats=1)
    except KernelUnavailable as exc:
        pytest.skip(str(exc))


def _capture(*,signed=False,negative_weight=False):
    n=64
    owner=CorticalSynapticMesh(3,n,seed=71,connections_per_source=4,
                              collect_telemetry=True)
    # Force duplicate target order with high dynamic range and subnormal.
    owner.zone_targets[:,0,0]=owner.zone_targets[:,0,1]=0
    owner.zone_connection_weights[:,0]=torch.tensor([.5,.25,.125,.125])
    if negative_weight:
        owner.zone_connection_weights[1,2,1]=-0.
    start=deepcopy(owner)
    gen=torch.Generator().manual_seed(74)
    x=torch.rand(3,1,n,generator=gen)*1.5
    x[0,0,1]=torch.finfo(torch.float32).tiny/4
    x[1,0,2]=0.
    rec=Recorder(owner,12)
    with rec.capture():
        for tick in range(10):
            if tick in (1,4,8):
                x=x.clone();x[0,0,tick]=1.25
            if tick==6:
                x=torch.rand(3,1,n,generator=gen)
            if signed and tick in (2,3,7):
                x=x.clone();x[1,0,2]=-0. if tick==2 else -.2 if tick==3 else 0.
            chemistry=MeshChemicalSnapshot(tick,"awake",
                    {"ach":.4+.03*tick,"p_release":1.+.04*tick,"ne":.2+.07*tick,
                     "da_phasic":.1,"nmda_gain":1.},
                    torch.tensor([[.8,.03,.2],[.4+.01*tick,.12,.1],[.95,.01,.3]]),
                    {"ne":.3})
            owner.integrate(x,torch.tensor([.8,.4+.01*tick,1.]),chemistry,tick,
                            capture_eligibility=True,prediction_error_by_zone=torch.tensor([.2,.7,.5]))
    return rec,start


def test_compiled_raw_frames_changing_chemistry_duplicate_and_partial_rows():
    r,_=_capture()
    result=_qualify(r)
    assert result["all_raw_fields_frames_and_owners_exact"]
    assert result["unique_frames"]==10
    rows=result["rows"][0]["endpoints"]
    for m in ("c_dense","c_indexed","c_dense_eligibility","c_indexed_eligibility"):
        counts=rows[m][0]["counts"]
        assert counts["compiled_projection_calls"]==10
        assert counts["projection_fallback_calls"]==0
        assert counts["full_rows"]+counts["partial_rows"]+counts["reused_rows"]==30
        assert rows[m][0]["raw_projection_checks"]==10
    assert rows["c_indexed"][0]["counts"]["partial_rows"]>0
    assert rows["c_indexed"][0]["counts"]["recomputed_columns"]<rows["c_dense"][0]["counts"]["recomputed_columns"]
    assert rows["c_indexed_eligibility"][0]["counts"]["compiled_eligibility_calls"]==10
    assert rows["c_indexed_eligibility"][0]["raw_eligibility_checks"]==10
    native=rows["native_projection_c_eligibility"][0]
    assert native["counts"]["compiled_projection_calls"]==0
    assert native["counts"]["compiled_eligibility_calls"]==10
    assert native["raw_eligibility_checks"]==10


def test_signed_zero_negative_fallback_and_rebuild():
    rec,_=_capture(signed=True)
    result=_qualify(rec)
    counts=result["rows"][0]["endpoints"]["c_indexed_eligibility"][0]["counts"]
    assert 0<counts["projection_fallback_calls"]<10
    assert counts["eligibility_fallback_calls"]==counts["projection_fallback_calls"]
    assert counts["compiled_projection_calls"]+counts["projection_fallback_calls"]==10
    assert counts["full_rows"]>=2*3   # at least initial and recovery rebuild


def test_unqualified_weight_falls_back_entire_segment():
    rec,_=_capture(negative_weight=True)
    result=_qualify(rec)
    counts=result["rows"][0]["endpoints"]["c_indexed_eligibility"][0]["counts"]
    assert counts["compiled_projection_calls"]==0
    assert counts["compiled_eligibility_calls"]==0
    assert counts["projection_fallback_calls"]==10


def test_fixed_graph_version_guard():
    owner=CorticalSynapticMesh(2,8,seed=71,connections_per_source=2)
    try:
        with qualified_kernel() as (lib,_,_):
            c=_Compiled(owner,lib,indexed=True,eligibility=True)
            owner.zone_targets[0,0,0]=1
            with pytest.raises(RuntimeError,match="graph changed"):
                c(torch.zeros(2,1,8),owner.zone_targets,owner.zone_connection_weights,2)
    except KernelUnavailable as exc:
        pytest.skip(str(exc))
