"""Diagnostic group opportunity-loss arithmetic over frozen generated U16 VOI.
No learned policy, no fresh replay, no pooled iid assumption across strata.
"""
from pathlib import Path
from hashlib import sha256
from fractions import Fraction as F
import gzip,json,argparse
from group_event_risk_certificate import upper_cp,min_zero_failure_groups
from computation_risk_certificate import _radius
from benchmark_computation_risk_gy27 import serial

ARMS=('terminal','guarantee','completion')
GRANT=3*2048+17+1+512


def chosen(r,policy):
    def score(i):
        f=r['actions'][i]['features']
        if policy=='terminal': return (-f['terminal'],-f['guard_paths'],-f['reach'],-f['completion'],i)
        if policy=='guarantee': return (-f['guaranteed'],-f['reach'],-f['completion'],i)
        if policy=='completion': return (-f['completion'],f['guard'],-f['reach'],i)
        raise ValueError(policy)
    return r['actions'][min(range(len(r['actions'])),key=score)]


def work(r,a,policy):
    fee=r['cheap_fee']+1+(r['rich_fee'] if policy in ('terminal','guarantee') else 0)
    w=r['base_work']+fee+a['external']+a['post_work']
    cap=r['base_work']+GRANT
    if w>cap: raise ValueError('cap violation')
    return w,cap


def run(path):
    raw=Path(path).read_bytes()
    if sha256(raw).hexdigest()!='efe13c851e14f6ef6c8e828c65d8884a05f77b601fe957dd62f0c9e6719e3ccb':
        raise ValueError('not frozen U16 VOI')
    x=json.loads(gzip.decompress(raw))
    result={}
    # 2 splits, 4 distinct controlled strata, 3 static arms, 5 constraints.
    # This fixed illustrative family is retrospective, not a calibration.
    m=2*4*len(ARMS)*5
    delta=F(1,20);level=delta/m
    for part in ('gate','held'):
        rows=x['parts'][part]
        if len(rows)!=32 or len({r['seed'] for r in rows})!=32 or not all(r['eligible'] for r in rows):
            raise ValueError('unexpected owner inventory')
        groups={}
        for r in rows: groups.setdefault(r['family'],[]).append(r)
        if len(groups)!=4 or any(len(rs)!=8 for rs in groups.values()):
            raise ValueError('unexpected strata')
        result[part]={}
        for family,rs in groups.items():
            n=len(rs);rad=_radius(n,m,delta)
            stats={}
            for policy in ARMS:
                accepted=opp=miss=0
                total_work=baseline_work=0;paired=[]
                gain_total=oracle_gain_total=0
                for r in rs:
                    a=chosen(r,policy);b=chosen(r,'terminal')
                    gain=a['gain'];oracle=max(z['gain'] for z in r['actions'])
                    assert 0<=gain<=oracle<=1 # this frozen artifact only
                    accepted+=int(gain>0);opp+=int(oracle>0);miss+=int(gain<oracle)
                    gain_total+=gain;oracle_gain_total+=oracle
                    w,cap=work(r,a,policy);v,_=work(r,b,'terminal')
                    total_work+=w;baseline_work+=v
                    paired.append(F(w-v,cap))
                # Raw gain metadata doesn't expose unsafe acceptance proof
                # receipts. This zero-failure value is only the best-case
                # hypothetical upper bound, not a measured unsafe count.
                upper_unsafe_best_case=upper_cp(accepted,0,level)
                stats[policy]=dict(groups=n,accepted_positive_gain_groups=accepted,
                    oracle_opportunity_groups=opp,missed_opportunity_groups=miss,
                    positive_gain_total=gain_total,oracle_gain_total=oracle_gain_total,
                    unsafe_count_independently_replayed=None,
                    best_case_if_zero_unsafe_upper=upper_unsafe_best_case,
                    upper_miss_given_oracle_opportunity=upper_cp(opp,miss,level),
                    lower_coverage=max(F(0),F(accepted,n)-rad),
                    lower_opportunity=max(F(0),F(opp,n)-rad),
                    total_work=total_work,strong_static_work=baseline_work,
                    upper_paired_normalized_work_difference=min(F(1),sum(paired,F(0))/n+2*rad),
                    admitted=False)
            result[part][family]=stats
        # exact reconstruction of original recorded static metrics for all three.
        for p in ARMS:
            assert sum(v[p]['positive_gain_total'] for v in result[part].values())==x['summary'][part]['metrics'][p]['gain']
            assert sum(v[p]['total_work'] for v in result[part].values())==x['summary'][part]['metrics'][p]['work']
    return {'source_sha256':sha256(raw).hexdigest(),'family_tests':m,'per_test_level':level,
        'ideal_zero_failure_eligible_groups':{'unsafe_alpha_0.05':min_zero_failure_groups(F(1,20),level),
                                            'miss_beta_0.10':min_zero_failure_groups(F(1,10),level)},
        'hypothetical_32_iid_groups_zero_failures_upper_not_valid_for_stratified_archive':upper_cp(32,0,level),
        'ideal_8_eligible_groups_zero_failure_upper':upper_cp(8,0,level),
        'parts':result,'note':'GATE 5000-link and shifted HELD 10000-link, distinct fixed strata (8 owners/family), not iid pooled. Only three static predeclared arms; hindsight actual action gain defines opportunity, not deployable cost comparator. Cost vs frozen terminal. Metadata only, no row/unsafe replay, no statistical admission.'}


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--input',required=True);p.add_argument('--output',required=True)
    a=p.parse_args()
    Path(a.output).write_text(json.dumps(run(a.input),default=serial,sort_keys=True,indent=2)+'\n')
