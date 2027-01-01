import json
from pathlib import Path
from ..purple_hkb_continuous_interaction_jan01.records import load

def _check(ok):
    if not ok:raise ValueError("actual record invariant failed")

def main():
    p=Path(__file__).parent
    records=list(load(p))
    for d in records:
        _check(d['reuse_heap']==4069 and d['complete_heap']==3985 and d['seal_heap']==104)
        _check(d['reuse_initial']['bootstrap']['reconstructed']==list(range(8)))
        _check(d['external_reseal_blocked'])
        _check(d['final_audit']['inventory']['reconstructed']==list(range(8)))
        _check(d['dependent_prior']['exact_all'] and not d['dependent_prior']['old_category_current'])
        _check(d['unrelated_prior']['exact_all'] and d['unrelated_prior']['old_category_current'])
        for s in d['stages']:
            _check(s['exact_all'] and s['performance']['scope_counts']==dict(near_exact=32,refused=0,wrong=0))
            for k,i in (('target',0),('guard',1)):
                m=s[k+'_reuse']['audits'][0]['inventory'];_check(m['reconstructed']==[i] and m['reused']==[j for j in range(8)if i!=j])
            m=s['admit_reuse']['independent_audits'][0]['inventory'];_check(m['reconstructed']==[] and m['reused']==list(range(8)))
    _check(len(records)==2)
    print('2 exact matched records verified')
if __name__=='__main__':main()
