"""Offline R15 native geometry certificate, no training or production edits."""
import numpy as np
import pytest
import torch

from tools.probes.nightlab_round15_rank_budget import (
    study, analyze, row_gram_chunks, gram_action_chunks, balanced, pivot_indices,
)


def test_native_rank_and_missing_direction_with_exact_rollback():
    # The full tiny experiment (including repeat on same owner).
    old=torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        report=study()
    finally:
        torch.set_num_threads(old)
    c=report["capture"]; a=report["analysis"]
    assert c["positions"]==c["eventful_positions"]==18
    assert c["physical_ticks"]==108 and c["repeated_physical_ticks"]==18
    assert c["same_owner_repeat_exact"] and c["exact_rollbacks"]==7
    assert c["repeated_receipts"]==c["receipts"][:3]
    assert all(r["restored_sha"]==c["anchor_sha"] for r in c["receipts"] if "restored_sha" in r)
    assert a["shape"]==[18,516]
    assert a["rank"]==a["gram_rank"]==18
    assert a["gram_max_abs_error"]<1e-12
    assert a["gram_spectrum_max_abs_error"]<1e-12
    cases={ (r["budget"],r["method"]):r for r in a["results"]}
    for name in ("prefix","uniform","balanced","train_pivot"):
        lost=cases[16,name]
        w=lost["witness"]; m=w["artificial_response_target"]
        assert lost["rank"]==16 and w["sampled_l2"]<1e-12
        assert w["full_l2"]>.5 and abs(w["unit_norm"]-1.)<1e-12
        assert m["full_materialized_residual_l2"]<1e-12
        assert m["full_step_svd_agreement_l2"]<1e-12
        assert m["matrix_free_cg_verified"]
        assert m["matrix_free_step_agreement_l2"]<1e-10
        assert m["sampled_least_squares_residual_l2"]==pytest.approx(1.,abs=1e-12)
        assert m["sampled_residual_lower_bound_at_twice_full_step"]>.999999
        assert cases[32,name]["rank"]==18
        # Observed full rank does not imply held-out reconstruction.
        assert cases[32,name]["held_relative_reconstruction_error"]>.3
    assert not report["release_permitted"] and not report["g3_capacity_claimed"]


def test_blocked_row_gram_rectangular_strided_float32():
    x=np.arange(29*18,dtype=np.float32).reshape(29,18)[::2,::2]
    ref=x.astype(np.float64)@x.astype(np.float64).T
    for block in (1,2,4,9,17):
        np.testing.assert_array_equal(row_gram_chunks(x,block),ref)
        v=np.arange(len(x),dtype=np.float64)
        np.testing.assert_array_equal(gram_action_chunks(x,v,block),ref@v)
    with pytest.raises(ValueError): row_gram_chunks(x,0)


def test_deterministic_pivot_after_rank_exhaustion_and_no_repeats():
    x=np.array([[1.,2.,0.,4.,0.],[2.,4.,0.,8.,0.]])
    assert pivot_indices(x,4)==[3,0,1,2]
    for budget in (4,8,16,32,64):
        ids=balanced(budget)
        assert len(set(ids))==budget
        assert min(ids)>=0 and max(ids)<516


def test_rank_deficient_and_near_singular_not_certified_as_full():
    # Real SVD is the authority near a squared-condition Gram noise floor.
    x=np.zeros((3,516),dtype=np.float64)
    x[:,:2]=[[1,1],[1,1+1e-8],[1,1-1e-8]]
    out=analyze(x)
    assert out["rank"]==1
    assert all("artificial_response_target" not in (r["witness"] or {}) for r in out["results"])
    with pytest.raises(ValueError): analyze(np.ones((3,515)))
