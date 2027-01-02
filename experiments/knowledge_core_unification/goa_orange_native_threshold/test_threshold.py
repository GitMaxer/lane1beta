"""Pure classification and admission controls, not native evidence."""
import numpy as np
import pytest
from .threshold import choose_policy,target_caps,compare_margin,margin_summary,WARM_CANDIDATES


def cal(gaps):
    return dict(candidates=[dict(warm_ticks=k,stock_margin=dict(min_abs_margin=v,comparator_invalid_rows=0)) for k,v in zip(WARM_CANDIDATES,gaps,strict=True)])


def test_frozen_calibration_uses_complete_owners_only_and_tie_default():
    a=cal([3.,1.,2.,4.]);b=cal([4.,1.5,2.,4.]);incomplete=cal([0.,0.,0.,0.]);incomplete['candidates'].pop()
    r=choose_policy([a,b,incomplete]);assert r['qualified'] and r['warm_ticks']==32 and r['complete_calibration_owners']==2
    assert choose_policy([a,incomplete])['warm_ticks']==64 and not choose_policy([a,incomplete])['qualified']
    assert choose_policy([cal([1.,1.,1.,1.]),cal([1.,1.,1.,1.])])['warm_ticks']==64


def test_target_caps_common_positive_only():
    a=[dict(key=(0,1,1,'object'),cap=.1),dict(key=(0,2,1,'relation'),cap=.08)];b=[dict(key=(0,1,1,'object'),cap=.09),dict(key=(0,2,1,'relation'),cap=0.)]
    assert target_caps(a,b,.5)=={(0,1,1,'object'):.045}
    with pytest.raises(ValueError):target_caps(a,b,.6)


def row(m,eligible,spikes,*,valid=True):
    e=np.array(eligible,dtype=bool);m=np.array(m,dtype=float)
    return dict(tick=1,zone=0,margin=m,eligible=e,spikes=np.array(spikes),comparator_valid=valid,
                refractory=(~e).astype(float),down=np.zeros_like(e))


def test_common_eligibility_and_robust_crossing_separate_from_small_numerical():
    a=row([-1e-2,-1e-6,-1.,.1],[True,True,False,True],[0,0,0,1])
    b=row([1e-2,1e-6,1.,.11],[True,True,False,False],[1,1,0,0])
    r=compare_margin([a],[b]);assert r['eligible_cells']==2 and r['spike_flips_all']==3
    assert r['spike_flips_common_eligible']==r['sign_crossings_common_eligible']==2
    assert r['robust_margin_crossings']==1 and r['explained_common_eligible_crossings']==2
    assert margin_summary([a])['eligible_cells']==3 and margin_summary([a])['min_abs_margin']==pytest.approx(1e-6)
    bad=row([1.,2.,3.,4.],[True]*4,[0]*4,valid=False)
    assert compare_margin([a],[bad])['invalid_rows']==1
    assert margin_summary([bad])['min_abs_margin'] is None


def test_margin_delta_no_crossing_is_not_spike_effect():
    a=row([-.1,-.01,.5],[True]*3,[0,0,1]);b=row([-.09,-.001,.51],[True]*3,[0,0,1])
    r=compare_margin([a],[b]);assert r['eligible_margin_max']==pytest.approx(.01)
    assert r['spike_flips_all']==0 and r['sign_crossings_common_eligible']==0
    assert r['max_delta_over_gap']==pytest.approx(.9)
    with pytest.raises(ValueError):compare_margin([a,a],[b])
