import itertools
import random
import pytest
from tools.probes.segmented_checkpoint_plan import segmented_checkpoint_plan


def brute(act,snap):
    n=len(act);best=None
    for bits in itertools.product((0,1),repeat=n-1):
        cuts=[0]+[i+1 for i,b in enumerate(bits) if b]+[n]
        segments=list(zip(cuts,cuts[1:]))
        peak=sum(snap[i] for i,j in segments)+max(sum(act[i:j]) for i,j in segments)
        candidate=(peak,len(segments))
        if best is None or candidate<best:best=candidate
    return best


def test_uneven_cost_planner_matches_exhaustive_oracle():
    r=random.Random(23)
    for n in range(1,9):
        for _ in range(20):
            a=[r.randrange(0,30) for _ in range(n)];s=[r.randrange(0,20) for _ in range(n)]
            p=segmented_checkpoint_plan(a,s)
            assert (p['modeled_peak_bytes'],len(p['segments']))==brute(a,s)
            assert p['extra_forward_steps']==n and p['full_runtime_or_GPU_memory_claimed'] is False


def test_uniform_case_budget_and_exact_explicit_accounting():
    p=segmented_checkpoint_plan([10]*20,[10]*20,budget_bytes=100)
    assert p['budget_feasible'] and p['modeled_peak_bytes']==90
    assert p['one_segment_peak_bytes']==210
    assert segmented_checkpoint_plan([10]*20,[10]*20,budget_bytes=89)['budget_feasible'] is False


@pytest.mark.parametrize('bad',[([],[]),([1],[1,2]),([True],[1]),([-1],[1]),([1.5],[1]),([1]*65,[1]*65)])
def test_bounded_input_validation(bad):
    with pytest.raises(ValueError):segmented_checkpoint_plan(*bad)
