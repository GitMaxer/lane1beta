"""Offline response geometry accounting, physical rollback and equal budgets."""
from unittest.mock import patch
import math

import numpy as np
import pytest
import torch

from ziwago.organism.trainer_handoff import data_sha256
from tools.probes.nightlab_round13_query_cost import (
    study,fixture,capture_query,layouts,fit_centered,errors,
)


def test_centered_solver_exact_linear_response_without_holdout_fit():
    J=np.array([[.25,-2.,3.],[4.,.125,-.5]])
    base=np.array([1.,2.,3.])
    center={"fields":{"score":torch.tensor(base,dtype=torch.float64)}}
    for V in layouts().values():
        measured=[{"actual_coordinate":v.tolist(),"fields":{"score":torch.tensor(base+v@J)}} for v in V]
        result,X=fit_centered(measured,"score")
        assert np.allclose(result,J,rtol=0.,atol=1e-14)
        assert np.linalg.cond(X)==pytest.approx(1.)
        v=np.array([.15,.2])
        heldout=[{"actual_coordinate":v.tolist(),"fields":{"score":torch.tensor(base+v@J)}}]
        metrics=errors(center,heldout,"score",result)
        assert metrics["rmse"]<1e-14 and metrics["zero_model_rmse"]>0
        # Perturbing heldout native output cannot alter train-only fit.
        heldout[0]["fields"]["score"]+=1.
        assert errors(center,heldout,"score",result)["rmse"]==pytest.approx(1.)
        assert np.array_equal(fit_centered(measured,"score")[0],result)


def test_heldout_geometry_fixed_and_native_cost_accounting():
    d=study(dwell=3,capacitance=.1,ff_strength=2.)
    assert d["query_count"]==18 and d["physical_ticks"]==54
    assert d["anchor_restore_count"]==d["anchor_sha_check_count"]==36
    assert d["center_repeat_exact"] and d["restore_sha"]==d["anchor_sha"]
    assert d["end_state_receipt_count"]==18
    assert d["queries"][0]["end_state_sha"]==d["queries"][1]["end_state_sha"]
    assert d["shared_heldout_queries"]==8 and d["same_anchor_direction_holdout_only"]
    assert not d["release_permitted"] and not d["gradient_claimed"]
    assert all(r["restored_sha"]==d["anchor_sha"] and r["row_mass_residual"]==[0.,0.]
               and r["ticks"]==[1,2,3] for r in d["queries"])
    a=[r for r in d["queries"] if r["group"]=="axes"]
    h=[r for r in d["queries"] if r["group"]=="hadamard"]
    hold=[r for r in d["queries"] if r["group"]=="heldout"]
    assert len(a)==len(h)==4 and len(hold)==8
    for name in ("axes","hadamard"):
        r=d["layout_results"][name]
        assert r["train_queries"]==4 and r["train_physical_ticks"]==12
        assert r["pair_condition"]==pytest.approx(1.,abs=1e-6)
        assert all(m["rmse"]>=0 and math.isfinite(m["rmse"]) for m in r["metrics"].values())
    assert d["query_total_seconds"]["native_capture"]>0
    assert d["study_wall_seconds"]>=sum(d["group_wall_seconds"].values())


def test_failed_native_validation_still_restores_full_anchor():
    c=fixture(19,capacitance=.1,ff_strength=2.,dwell=3)
    anchor=c.export_runtime_state();sha=data_sha256(anchor)
    with patch("tools.probes.nightlab_round13_query_cost.validate_zonal_destination_support",
               side_effect=RuntimeError("controlled validator failure")):
        with pytest.raises(RuntimeError,match="controlled validator failure"):
            capture_query(c,anchor,sha,[.25,0.])
    assert data_sha256(c.export_runtime_state())==sha
