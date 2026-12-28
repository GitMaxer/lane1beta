import torch,pytest
from ziwago.research.lif_memory_shadow import FourLIFMemoryShadow

def test_zero_stays_silent_and_exact_state_budget():
    bank=FourLIFMemoryShadow(8,feedback=.3)
    for _ in range(100):assert not bank.step(torch.zeros(8)).count_nonzero()
    assert bank.state_bytes()==8*8*4

def test_causal_previous_context_feedback_not_current():
    cut=FourLIFMemoryShadow(2,feedback=0);loop=FourLIFMemoryShadow(2,feedback=.3)
    x=torch.ones(2)
    assert torch.equal(cut.step(x),loop.step(x))
    assert not torch.equal(cut.step(torch.zeros(2)),loop.step(torch.zeros(2)))

def test_bad_input_no_state_mutation():
    bank=FourLIFMemoryShadow(2)
    bank.step(torch.ones(2));u=bank.u.clone();s=bank.s.clone()
    with pytest.raises(ValueError):bank.step(torch.tensor([float("nan"),1.]))
    assert torch.equal(u,bank.u) and torch.equal(s,bank.s)


def test_gating_checks_current_actual_coordinate_and_no_recurrence_during_silence():
    bank=FourLIFMemoryShadow(2,feedback=.3,input_gated=True)
    cut=FourLIFMemoryShadow(2,feedback=0,input_gated=True)
    x=torch.ones(2)
    assert torch.equal(bank.step(x),cut.step(x))
    for _ in range(32):
        assert torch.equal(bank.step(torch.zeros(2)),cut.step(torch.zeros(2)))
