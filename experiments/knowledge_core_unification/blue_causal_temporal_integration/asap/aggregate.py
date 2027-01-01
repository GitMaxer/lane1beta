"""Aggregate all assigned source panels; never drop failed controls."""
import argparse,json,lzma
from collections import Counter
from pathlib import Path
def aggregate(rows):
    out=dict(worlds=len(rows),cal_enabled=sum(w['cal']['enabled'] for w in rows),risk_buckets=[w['risk_buckets'] for w in rows],conditions={})
    for domain in rows[0]['held']:
        q=dict(strict_worlds=sum(w['held'][domain]['strict_pass'] for w in rows))
        for mode in ('cal_policy','diagnostic'):
            ps=[p for w in rows for p in w['held'][domain][mode]]
            a={}
            for arm in ('policy','single','paired_clock','paired_repeat','paired_sham','matched_fixed'):
                xs=[p[arm] for p in ps]
                a[arm]={k:sum(x[k] for x in xs) for k in ('n','full','extra_slots','total_slots','extra_dose','net','lost_prior_correct_simple','prior_correct_simple')}
                a[arm]['simple']=[sum(x['simple'][i] for x in xs) for i in (0,1)]
            why=Counter();coverage=Counter()
            for p in ps:why.update(p['reasons']);coverage.update(p['coverage_diagnostic'])
            a['reasons']=dict(why);a['coverage_diagnostic']=dict(coverage)
            a['dose_exact_source_panels']=sum(p['paired_dose_exact'] for p in ps)
            a['slot_matched_source_panels']=sum(p['policy']['extra_slots']==p['matched_fixed']['extra_slots'] for p in ps)
            q[mode]=a
        out['conditions'][domain]=q
    return out
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('receipt',type=Path);a=p.parse_args()
    b=a.receipt.read_bytes();rows=json.loads(lzma.decompress(b) if a.receipt.suffix=='.xz' else b)
    print(json.dumps(aggregate(rows),indent=2,allow_nan=False))
