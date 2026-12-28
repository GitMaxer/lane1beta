import torch
from types import SimpleNamespace
import pytest
from tools.probes.deep_research.native_event_recovery import capture_membrane,substitute_membrane,idle_tick,weight_pins

def fixture():
    p=SimpleNamespace(v_s=torch.tensor([1.,2.]),v_d=torch.tensor([3.,4.]),v_a=torch.tensor([5.,6.]),refr=torch.tensor([1.,0.]))
    return SimpleNamespace(moe_cortex=SimpleNamespace(columns=[SimpleNamespace(pyr=p)]))
def test_selective_observed_membrane_substitution_rolls_back():
    c=fixture();p=c.moe_cortex.columns[0].pyr;ref=capture_membrane(c)
    p.v_s.add_(1);p.refr.add_(3);post=capture_membrane(c)
    with substitute_membrane(c,ref,"refractory"):
        assert torch.equal(p.v_s,post[(0,"v_s")]) and torch.equal(p.refr,ref[(0,"refr")])
    assert torch.equal(p.refr,post[(0,"refr")])
    with pytest.raises(RuntimeError,match="fixture"):
        with substitute_membrane(c,ref,"voltage"):
            assert torch.equal(p.v_s,ref[(0,"v_s")]) and torch.equal(p.refr,post[(0,"refr")])
            raise RuntimeError("fixture")
    assert all(torch.equal(v,capture_membrane(c)[k]) for k,v in post.items())

def test_invalid_geometry_refused_before_any_mutation():
    c=fixture();ref=capture_membrane(c);ref[(0,"v_a")]=torch.zeros(3);post=capture_membrane(c)
    with pytest.raises(ValueError,match="geometry"):
        with substitute_membrane(c,ref,"voltage"):pass
    assert all(torch.equal(v,capture_membrane(c)[k]) for k,v in post.items())

def test_actual_native_zero_input_tick_no_learning_and_pins():
    from tools.probes.deep_research_v_native_continual import make_core
    c=make_core(628)
    c.learning_enabled=False;c.life.learning_enabled=False;c.spiking_language_loop.learning_enabled=False
    w=weight_pins(c);tick=c.chemistry.tick
    r=idle_tick(c)
    assert r["actual_idle_tick"] and r["tick"]==tick+1 and r["clock"]==r["tick"]
    assert weight_pins(c)["projector"]==w["projector"]
    with pytest.raises(RuntimeError,match="closed learning"):
        c.learning_enabled=True;idle_tick(c)

def test_no_extra_window_receipt_does_not_invent_optional_keys():
    from tools.probes.deep_research.native_mode_generation import physical_observation
    base={"tick_before":10,"tick_after":13,"frame_ticks":[11,12,13]}
    assert physical_observation(base,0)==base
    extra={**base,"physical_frame_ticks":[11,12,13],"recovery_windows":[{"actual_ticks":3}]}
    assert physical_observation(extra,1)==extra
