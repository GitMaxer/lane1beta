"""Fresh grammar / fresh native owners: independent R14-R16 replication."""
from pathlib import Path
import importlib.util
import pytest
import torch

PATH=Path(__file__).parents[1]/"docs/research/night-lab-20261227/round-17-memory-replication.py"
s=importlib.util.spec_from_file_location("nightlab_memory_replication",PATH)
probe=importlib.util.module_from_spec(s);s.loader.exec_module(probe)

@pytest.fixture(scope="module")
def fresh():
    torch.set_num_threads(1)
    return probe.fresh_role_geometry(53,n_eval=3)

def test_fresh_disjoint_syntax_transport_replicates_exact_native_receipts(fresh):
    assert len(fresh["fit"])==5
    for r in fresh["results"]:
        o=r["observations"]
        assert o["forward"]==o["aligned"] and o["reverse"]==o["aligned_reverse"]
        assert r["ids"][0]!=r["ids"][1]
        assert all(v["owner_sha"]==fresh["owner_sha"] and
                   v["sensory_sha"]==fresh["sensory_sha"] for v in o.values())

def test_fresh_role_inverse_ca3_trace_collision_and_common_midpoint(fresh):
    for r in fresh["results"]:
        assert r["cos"]>.985
        assert r["imprint"]==[0,0] and r["trace_status"]==["unique","ambiguous"]
        assert r["trace_after"]==[] and "collides" in r["append"]
        assert max(r["midpoint_distances"])==pytest.approx(r["rho"],abs=1e-7)
        assert r["rho"]<.07

def test_adversarial_fresh_adapter_exact_source_replication():
    torch.set_num_threads(1)
    apis=(("pre14",probe.archived(probe.PRE14)),("pre16",probe.archived(probe.PRE16)),
          ("current",probe.current))
    r=probe.adapter_replication(53,apis)
    # Ordinary raw package, stage, receipt and score equality asserted in
    # actual independent probe. Confirm actual historical fail-open cases.
    a=r["adverse"]
    assert a["pre14"]["rehashed_zero"]["accepted"]
    assert not a["pre14"]["rehashed_zero"]["retained_signbit"]
    assert not a["current"]["rehashed_zero"]["accepted"]
    for key in ("train_rescale","heldout_rescale"):
        assert a["pre14"][key]["accepted"]
        assert not a["pre16"][key]["accepted"] and not a["current"][key]["accepted"]
    for key in ("raw_norm_overflow","weighted_sdr_overflow"):
        assert a["pre16"][key]["accepted"]
        assert a["pre16"][key]["value"]["supplied_probes_pass"]
        assert not a["current"][key]["accepted"]
