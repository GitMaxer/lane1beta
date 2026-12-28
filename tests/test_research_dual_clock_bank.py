import torch,pytest
from ziwago.research.dual_clock_bank import DualClockBank
from tools.probes.deep_research_v_shd_dual_clock import padded,KINDS,BINS,DIM

def test_exact_event_only_silence_invariance_and_physical_difference():
    a=torch.linspace(.2,.99,8).reshape(8,1,1)
    stream=torch.zeros(BINS,DIM);stream[1,0]=1;stream[80,3]=2
    outcomes=[]
    for kind in KINDS:
        bank=DualClockBank(DIM,a,tuple(range(8)));dual=DualClockBank(DIM,a);physical=DualClockBank(DIM,a,())
        for x in padded(stream,kind):
            bank.step(x);dual.step(x);physical.step(x)
        assert bank.state_bytes()==dual.state_bytes()==physical.state_bytes()==8*DIM*4
        assert torch.equal(dual.state[1::2],bank.state[1::2])
        assert torch.equal(dual.state[::2],physical.state[::2])
        outcomes.append((bank.state,dual.state))
    for bank,dual in outcomes[1:]:
        assert torch.equal(bank,outcomes[0][0])
        assert not torch.equal(dual,outcomes[0][1])

def test_native_recurrence_and_fail_closed_overflow():
    a=torch.full((8,1,1),.9);bank=DualClockBank(2,a,())
    old=bank.state.clone();x=torch.ones(2)
    assert torch.equal(bank.step(x),a*old+x)
    old=bank.state.clone()
    with pytest.raises(ValueError):bank.step(torch.tensor([float("nan"),1.]))
    assert torch.equal(old,bank.state)
    with pytest.raises(ValueError):DualClockBank(2,a,(1,1))
