"""Actual integrated route receipt and forced-route preservation."""
import pytest,torch
from tools.probes.cam_native_phase51 import build_route_fixture
from ziwago.research.cam_route_budget import route_budget_trial,calibrate_route_budget
from ziwago.research.cam_stepwise import _identity
from ziwago.organism.trainer_handoff import runtime_source_sha256

def test_actual_native_route_budget():
    core,*_=build_route_fixture(197);source=runtime_source_sha256()
    core.learning_enabled=False;core.life.learning_enabled=False
    def scope(mode,**kw):
        return route_budget_trial(core,mode=mode,anchor_sha256=_identity(core),source_sha256=source,disposable=True,max_steps=32,**kw)
    x=torch.zeros(core.moe_cortex.n_in)
    with scope("observe") as rows:
        for i in range(10):
            out=core.life.tick(core,x.clone())
            assert out.active_expert_ids==rows[-1]["active_ids"]
    assert all(r["chosen_k"]==r["native_k"] and r["cortex_complete"] for r in rows)
    cal=calibrate_route_budget(rows,source_sha256=source,n_columns=core.moe_cortex.n_columns)
    with scope("low") as low:
        out=core.life.tick(core,x)
        assert len(out.active_expert_ids)==2 and low[-1]["chosen_k"]==2
        out=core.life.tick(core,x,route_lock_ids=[0,1])
        assert set(out.active_expert_ids)=={0,1} and low[-1]["forced"]
    with scope("adaptive",calibration=cal) as adaptive:
        core.life.tick(core,x)
        r=adaptive[0];assert r["chosen_k"]==(r["native_k"] if r["entropy"]>=cal.threshold else 2)
    with scope("yoked",plan=(2,)) as yoked:
        core.life.tick(core,x,route_lock_ids=[0,1])
        core.life.tick(core,x)
        assert yoked[0]["forced"] and yoked[1]["chosen_k"]==2

def test_route_calib_reject_no_observations():
    with pytest.raises(ValueError):calibrate_route_budget([],source_sha256="x",n_columns=2)
