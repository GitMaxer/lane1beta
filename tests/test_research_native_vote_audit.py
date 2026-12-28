from ziwago.research.native_vote_audit import VotePolicy,fit,evaluate
def candidate(ep,**kw):
    d=dict(dht_episode_id=ep,status="positive",prefix_mismatch_count=0,current_owner=True,query_match=.8,ca3_match=.8,strength=.5);d.update(kw);return d
def test_current_owner_prefix_and_tie_refusal():
    p=VotePolicy(0.,0.,0.,0.)
    assert p.select({"comparisons":[candidate(1,current_owner=False),candidate(2,prefix_mismatch_count=1)]}) is None
    assert p.select({"comparisons":[candidate(1),candidate(2)]}) is None
    assert p.select({"comparisons":[candidate(1),candidate(2,strength=.4)]})==1
def test_calibration_no_novel_label_and_shift_counterexample():
    cal=[dict(kind="exact",target_episode=1,comparisons=[candidate(1)]),dict(kind="novel",target_episode=None,comparisons=[candidate(2,query_match=.1)])]
    (p,r),n=fit(cal);assert n==448 and r["correct"]==1 and r["novel_false"]==0
    assert evaluate(p,[dict(kind="novel",target_episode=None,comparisons=[candidate(2)])])["novel_false"]==1
