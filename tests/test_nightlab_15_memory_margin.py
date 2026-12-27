"""Offline geometry receipts and identifiability, no production changes."""
from pathlib import Path
from types import SimpleNamespace
import importlib.util
import math
import pytest
import torch

PATH=Path(__file__).parents[1]/"docs/research/night-lab-20261227/round-15-memory-margin.py"
s=importlib.util.spec_from_file_location("nightlab_memory_margin",PATH)
probe=importlib.util.module_from_spec(s);s.loader.exec_module(probe)

def test_analytic_pairwise_tie_and_abstention_cap_radius():
    memory=SimpleNamespace(w_ca3_attractors=torch.eye(3)[:2],
                           w_ca3_salience=torch.ones(2))
    selected=probe.certificate(memory,torch.tensor([1.,0.,0.]))
    assert selected["winner"]==0 and selected["kind"]=="tie"
    assert selected["radius"]==pytest.approx(math.sqrt(2-math.sqrt(2)),abs=1e-12)
    absent=probe.certificate(memory,torch.tensor([0.,0.,1.]))
    assert absent["winner"]==-1 and absent["kind"]=="acceptance"
    assert absent["radius"]==pytest.approx(math.sqrt(2-2*math.sqrt(.84)),abs=1e-12)

def test_native_no_sdr_decision_boundary_witness_and_inside_controls():
    torch.set_num_threads(1)
    rows=probe.sphere_sweep(7,count=4)
    assert len(rows)==7
    assert all(r["actual"]["winner"]==r["certificate"]["winner"] for r in rows)
    assert all(len(r["probes"])==4 and r["random_inside"]==12 for r in rows)
    assert any(not r["correct"] for r in rows) # robust is not necessarily correct

def test_actual_hybrid_sdr_gate_discontinuity_limits_smooth_certificate():
    torch.set_num_threads(1)
    r=probe.sdr_gate_witness()
    assert r["chord"]<2.1e-5
    assert r["rows"][0]["with_sdr"]["winner"]==-1
    assert r["rows"][1]["with_sdr"]["winner"]==0
    assert r["rows"][1]["with_sdr"]["raw_score"]>.5

def test_role_reversal_collapses_native_trace_but_not_dht_episode_identity():
    torch.set_num_threads(1)
    rows=probe.role_geometry(7,n_eval=3)
    assert len(rows)==3
    for r in rows:
        assert r["pair_cos"]>.985
        assert r["imprint_ids"]==[0,0] and r["trace_status"]==["unique","ambiguous"]
        assert r["trace_after"]==[]
        assert "collides" in r["append_outcome"]
        assert r["ids"][0]!=r["ids"][1]
        assert r["aligned_alt_distance"]==0.
        assert max(r["actual_midpoint_distances"])==pytest.approx(r["identifiability_max_radius"],abs=1e-7)
        assert r["identifiability_max_radius"]<.05

def test_real_single_pole_rejection_boundary_on_both_sides():
    torch.set_num_threads(1)
    rows=probe.rejection_witness()
    assert [r["kind"] for r in rows]==["rejection","acceptance"]
    assert all(0.<r["radius"]<.006 for r in rows)
