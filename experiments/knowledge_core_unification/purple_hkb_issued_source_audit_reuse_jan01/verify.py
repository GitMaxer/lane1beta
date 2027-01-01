import json
from pathlib import Path
from ..purple_hkb_continuous_interaction_jan01.records import load

def main():
    p=Path(__file__).parent
    records=list(load(p))
    for d in records:
        assert d['reuse_heap']==4069 and d['complete_heap']==3985 and d['seal_heap']==104
        assert d['reuse_initial']['bootstrap']['reconstructed']==list(range(8))
        assert d['external_reseal_blocked']
        assert d['final_audit']['inventory']['reconstructed']==list(range(8))
        assert d['dependent_prior']['exact_all'] and not d['dependent_prior']['old_category_current']
        assert d['unrelated_prior']['exact_all'] and d['unrelated_prior']['old_category_current']
        for s in d['stages']:
            assert s['exact_all'] and s['performance']['scope_counts']==dict(near_exact=32,refused=0,wrong=0)
            for k,i in (('target',0),('guard',1)):
                m=s[k+'_reuse']['audits'][0]['inventory'];assert m['reconstructed']==[i] and m['reused']==[j for j in range(8)if i!=j]
            m=s['admit_reuse']['independent_audits'][0]['inventory'];assert m['reconstructed']==[] and m['reused']==list(range(8))
    assert len(records)==2
    print('2 exact matched records verified')
if __name__=='__main__':main()
