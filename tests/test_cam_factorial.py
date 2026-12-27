from dataclasses import asdict
import pytest
from ziwago.research.cam_policy import CAMPolicy
from ziwago.research.cam_factorial import factorial_policies,summarize_factorial


def _report(n=4):
    p={'baseline':CAMPolicy(),**factorial_policies(2,CAMPolicy(tdr_gain=.5))}
    arms={}
    for arm,k in zip(p,[0,1,1,0]):
        rows=[dict(case_id=str(i),family_id=f'f{i}',completed_correct=bool(k),content_exact=bool(k),learned_eos=bool(k),empty=not bool(k),eventless_decisions=0,decision_count=1,physical_ticks=2) for i in range(n)]
        arms[arm]={'policy':asdict(p[arm]),'runtime_state_restored':True,'interventions':{},'free_generation':{'observed_rollout_receipts_verified':True,'rows':rows}}
    return {'same_initial_anchor':True,'arms':arms}


def test_factorial_negative_interaction_and_family_bootstrap():
    r=summarize_factorial(_report());e=r['metrics']['completed_correct']['paired_family_effects']
    assert e['interaction']['mean']==-2 and e['interaction']['ci95']==[-2,-2]
    assert r['baseline_positive_families']==0 and not r['release_permitted']
    r=summarize_factorial(_report(2));assert r['metrics']['completed_correct']['paired_family_effects']['interaction']['ci95'] is None
    bad=_report();bad['arms']['combined']['free_generation']['rows'][0]['family_id']='bad'
    with pytest.raises(ValueError,match='family'):summarize_factorial(bad)
