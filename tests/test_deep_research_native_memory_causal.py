from dataclasses import replace
import pytest,torch
from tools.probes.deep_research.native_memory_causal import PhysicalRead,compare_causal_reads

def arm(name,v,event=True):
    return PhysicalRead(name,event,torch.tensor([v,0.]),torch.tensor([0.,v]),torch.tensor([v,-v]),
                        1 if event else None,1 if event else None,2)

def test_paired_effects_and_eventless_never_fake_rank():
    xs=(arm("stock",1.),arm("without_pool_c",0.),arm("without_ca3",1.),arm("without_both",0.,False))
    r=compare_causal_reads(xs)
    assert r["paired"]["without_pool_c"]["input_l2"]==1
    assert r["paired"]["without_ca3"]["feature_l2"]==0
    assert r["paired"]["without_both"]["event_lost"] and r["paired"]["without_both"]["target_rank_delta"] is None
    assert r["feature_factorial_interaction_l2"] is None and not r["execution_permitted"]

def test_all_eventful_factorial_and_invalid_geometry():
    xs=(arm("stock",1.),arm("without_pool_c",0.),arm("without_ca3",1.),arm("without_both",0.))
    assert compare_causal_reads(xs)["feature_factorial_interaction_l2"]==0
    with pytest.raises(ValueError):compare_causal_reads(xs[:-1]+(replace(xs[-1],feature=torch.ones(3)),))
    with pytest.raises(ValueError):compare_causal_reads(xs[:-1]+(xs[0],))
