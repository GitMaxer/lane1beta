import math,torch,pytest
from ziwago.research.legendre_memory import LegendreMemory
def test_order_one_exact_zoh_and_dc_limit():
    m=LegendreMemory(2,10.,1);x=torch.tensor([1.,2.])
    assert abs(float(m.a[0,0])-math.exp(-.1))<1e-7
    assert abs(float(m.b[0,0])-(1-math.exp(-.1)))<1e-7
    for _ in range(300):m.step(x)
    assert torch.allclose(m.state[0],x,atol=1e-5)
def test_stable_order_eight_and_state_accounting():
    m=LegendreMemory(32,144.)
    assert m.report()["state_bytes"]==1024 and m.report()["parameter_bytes"]==288 and m.report()["spectral_radius"]<1
    old=m.state.clone()
    with pytest.raises(ValueError):m.step(torch.full((32,),float("nan")))
    assert torch.equal(old,m.state)
