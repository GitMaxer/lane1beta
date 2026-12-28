import torch,pytest
from ziwago.research.idle_roundoff import exponential_bound,measure_bound
from tools.probes.deep_research_v_idle_roundoff import run

def test_scalar_bound_and_subnormal_refusal():
    initial=torch.tensor([1.,-.7,0.],dtype=torch.float32)
    a=initial.clone()
    import math
    for _ in range(128):a.mul_(math.exp(-1/1000))
    assert measure_bound(initial,a,128,1000)["within"]
    with pytest.raises(ValueError,match="subnormal"):exponential_bound(torch.tensor([1e-40]),8,1000)

def test_actual_native_one_tick_and_later_bound():
    a=run(977,"ordinary",1,True);assert a["whole_idle_exact"] and a["whole_after_exact"]
    b=run(977,"floor",32,True)
    assert all(v["within"] for v in b["bounds"].values())
