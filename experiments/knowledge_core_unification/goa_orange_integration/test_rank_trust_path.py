import numpy as np
from .rank_trust_path import ProtectedRanking,CreditRanking,protected_rank_cap,select_rank_trust_step,apply_score_step

def test_exact_protected_rank_cap_and_top3():
    rows=(ProtectedRanking((0.,1.,2.),(0.,-2.,0.)),)
    a=protected_rank_cap(rows)
    assert a.status=='finite_rank_path_only' and .49999<a.alpha<.5
    assert np.argmin(apply_score_step(rows[0].scores,rows[0].delta,a.alpha))==0
    tie=protected_rank_cap((ProtectedRanking((0.,0.,1.),(1.,-1.,0.)),))
    assert tie.alpha==0
    b=protected_rank_cap((ProtectedRanking((0.,1.,2.,3.),(0.,0.,0.,-2.)),),topk=3)
    assert .49999<b.alpha<.5
def test_select_exact_rank_interval_with_separate_group_weights():
    old=(ProtectedRanking((0.,1.,2.),(0.,-2.,0.)),)
    new=(CreditRanking((1.,1.3,3.),(0.,-1.,0.),1,'a'),CreditRanking((0.,1.,2.),(0.,0.,0.),0,'b'))
    v=select_rank_trust_step(old,new)
    assert v.protected_unchanged and .3<v.alpha<.5 and v.calibration_mrr==1. and v.baseline_mrr==.75
    # Repeated observation in same group not expanded as independent weight.
    w=select_rank_trust_step(old,(new[0],)*20+(new[1],))
    assert w.calibration_mrr==v.calibration_mrr and w.baseline_mrr==v.baseline_mrr
    assert np.array_equal(apply_score_step(old[0].scores,old[0].delta,.9,enabled=False),old[0].scores)
def test_no_improvement_and_bounded_event_budget():
    old=(ProtectedRanking((0.,1.),(0.,0.)),)
    new=(CreditRanking((0.,1.,2.),(0.,1.,0.),0,'a'),)
    v=select_rank_trust_step(old,new)
    assert v.alpha==0 and v.status=='no_calibration_improvement'
    v=select_rank_trust_step(old,new,max_events=1)
    assert v.status=='calibration_event_budget_refused' and v.alpha==0
