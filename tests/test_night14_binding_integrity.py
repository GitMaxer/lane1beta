"""Known slot dependencies require coherent, typed coordinate observations."""
from copy import deepcopy
from pathlib import Path
import hashlib
import json
import random
import tempfile

import numpy as np
import pytest
import torch

from ziwago.organism.slot_binding import (
    capture_binding_dependencies, compare_binding_dependencies, fingerprint_tensor,
)
from ziwago.organism.trainer_handoff import data_sha256
from test_slot_binding_dependencies import build

ZONE="moe_cortex.synaptic_mesh.zone_targets"
REC="moe_cortex.synaptic_mesh.recurrent_targets"
PROJ="vsa_encoder.w_proj"
BASE="vsa_encoder.base_active_bins"
LAG="moe_cortex.lag_plv_router.axonal_delays_ms"


@pytest.mark.parametrize('bad',[None,{},"digest",{"shape":[2,4,2],"dtype":"torch.int64","sha256":"no"},
    {"shape":[2,4,2],"dtype":"torch.float32","sha256":"a"*64},
    {"shape":[True,4,2],"dtype":"torch.int64","sha256":"a"*64},
    {"shape":[2,0,2],"dtype":"torch.int64","sha256":"a"*64},
    {"shape":[2,4],"dtype":"torch.int64","sha256":"a"*64},
    {"shape":[2,4,2],"dtype":[],"sha256":"a"*64},
    {"shape":(2,4,2),"dtype":"torch.int64","sha256":"a"*64},
    {"shape":[2,5,2],"dtype":"torch.int64","sha256":"a"*64},
])
def test_identical_malformed_dependency_does_not_pass(bad):
    receipt=capture_binding_dependencies(build(17))
    receipt["coordinates"][ZONE]=bad
    result=compare_binding_dependencies(receipt,deepcopy(receipt))
    assert not result["coordinate_compatible"] and ZONE in result["unverified_dependencies"]
    assert not result["whole_organism_parity_proven"]


def test_unknown_receipt_and_malformed_tokenizer_do_not_pass():
    receipt=capture_binding_dependencies(build(17));other=deepcopy(receipt)
    other["unknown"]=[ZONE]
    assert ZONE in compare_binding_dependencies(receipt,other)["unverified_dependencies"]
    receipt["tokenizer_sha256"]=other["tokenizer_sha256"]="identical but not a hash"
    result=compare_binding_dependencies(receipt,other)
    assert not result["coordinate_compatible"] and "tokenizer_sha256" in result["unverified_dependencies"]


@pytest.mark.parametrize("group,value", [("unknown",ZONE),("unknown",[None]),("coordinates",[]),("routing_state",42)])
def test_malformed_metadata_groups_cannot_pass(group,value):
    receipt=capture_binding_dependencies(build(17))
    actual=deepcopy(receipt);actual[group]=value
    result=compare_binding_dependencies(receipt,actual)
    assert not result["coordinate_compatible"] and result["unverified_dependencies"]


def test_sparse_coordinate_capture_reports_unknown():
    c=build(17);c.moe_cortex.synaptic_mesh.zone_targets=c.moe_cortex.synaptic_mesh.zone_targets.to_sparse()
    receipt=capture_binding_dependencies(c)
    assert ZONE in receipt["unknown"]


def fixture(tmp_path):
    from test_v19_spiking_language import tiny_core
    from test_night06_vsa_identity import make_encoder
    random.seed(19);np.random.seed(19);torch.manual_seed(19)
    c=tiny_core()
    c.vsa_encoder=make_encoder(tmp_path)
    c.tokenizer_sha256=hashlib.sha256((tmp_path/"vocab.json").read_bytes()+
                                    (tmp_path/"merges.txt").read_bytes()).hexdigest()
    return c


@pytest.mark.parametrize('bad,path',[("fractional_map",ZONE),("out_of_bounds",REC),
    ("bad_proj_shape",PROJ),("bad_base",BASE),("delay",LAG),("nonfinite_complex",PROJ),
    ("tokenizer","tokenizer_sha256")])
def test_actual_native_binding_bad_coordinates_are_unknown(tmp_path,bad,path):
    c=fixture(tmp_path);m=c.moe_cortex;enc=c.vsa_encoder
    if bad=="fractional_map":m.synaptic_mesh.zone_targets=m.synaptic_mesh.zone_targets.float()+.5
    if bad=="out_of_bounds":m.synaptic_mesh.recurrent_targets[0,0]=m.synaptic_mesh.n_population
    if bad=="bad_proj_shape":enc.w_proj=enc.w_proj[:,:-1].clone()
    if bad=="bad_base":enc.base_active_bins=enc.base_active_bins.float()
    if bad=="delay":m.lag_plv_router.axonal_delays_ms[0,1]=0
    if bad=="nonfinite_complex":
        enc.w_proj=enc.w_proj.to(torch.complex64)
        enc.w_proj[0,0]=complex(1,float("nan"))
    if bad=="tokenizer":c.tokenizer_sha256="bogus"
    before=data_sha256(c.export_runtime_state())
    receipt=capture_binding_dependencies(c)
    assert path in receipt["unknown"]
    result=compare_binding_dependencies(receipt,deepcopy(receipt))
    assert not result["coordinate_compatible"] and path in result["unverified_dependencies"]
    assert data_sha256(c.export_runtime_state())==before


@pytest.mark.parametrize('bad',[torch.tensor([complex(1,float("nan"))]),
    torch.quantize_per_tensor(torch.tensor([1.]),.1,0,torch.qint8),
    torch.tensor([1.]).to_sparse()])
def test_invalid_fingerprint_types_fail_closed(bad):
    with pytest.raises(ValueError):
        fingerprint_tensor(bad)


def test_logical_negative_view_hash_matches_materialized_real_tensor():
    x=torch.tensor([1.,-0.,2.])
    view=torch._neg_view(x)
    before=x.clone()
    assert fingerprint_tensor(view)==fingerprint_tensor(-x)
    assert torch.equal(x.view(torch.uint8),before.view(torch.uint8))


def parity_receipt():
    with tempfile.TemporaryDirectory() as d:
        c=fixture(Path(d));sha=data_sha256(c.export_runtime_state())
        expected=capture_binding_dependencies(c)
        actual=capture_binding_dependencies(c)
        assert not expected["unknown"]
        result=compare_binding_dependencies(expected,actual)
        assert result["coordinate_compatible"] and result["same_routing_state"]
        assert data_sha256(c.export_runtime_state())==sha
        return dict(runtime_sha=sha,receipt_sha=data_sha256(expected),comparison=result,
                    receipt=expected)


def test_native_correct_binding_read_only():
    parity_receipt()


def composition_gap_receipt():
    """A deliberately omitted v1 dependency; not a whole-anchor verifier."""
    with tempfile.TemporaryDirectory() as d:
        c=fixture(Path(d));enc=c.vsa_encoder
        p0=enc.project_token_to_cortex(3).clone()
        before=capture_binding_dependencies(c);state0=data_sha256(c.export_runtime_state())
        old=enc.bpe_children[3]
        enc.bpe_children[3]=(old[1],old[0])
        p1=enc.project_token_to_cortex(3).clone()
        after=capture_binding_dependencies(c);state1=data_sha256(c.export_runtime_state())
        # No actual slot install; this demonstrates why v1 reports partial
        # compatibility only and the exact native v2 owner anchor is needed.
        compare=compare_binding_dependencies(before,after)
        assert before==after and state0!=state1
        assert not torch.equal(p0,p1) and not compare["whole_organism_parity_proven"]
        return dict(token=3,children_before=list(old),children_after=list(enc.bpe_children[3]),
                    coordinate_receipt_unchanged=before==after,coordinate_sha=data_sha256(before),
                    runtime_before=state0,runtime_after=state1,
                    projected_before_sha=data_sha256(p0),projected_after_sha=data_sha256(p1),
                    projection_delta_l2=float((p0-p1).norm()),comparison=compare)


def test_partial_v1_does_not_claim_whole_runtime_bpe_parity():
    composition_gap_receipt()


if __name__=="__main__":
    import sys
    result=composition_gap_receipt() if "--composition-gap" in sys.argv else parity_receipt()
    print(json.dumps(result,sort_keys=True))
