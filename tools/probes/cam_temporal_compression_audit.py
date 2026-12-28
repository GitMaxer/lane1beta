"""Receipt-only rank admission, packed-size and actual native factor audit."""
from __future__ import annotations
import argparse,gzip,json
from pathlib import Path
import math
import statistics


def audit(f):
    r=f['compression'];ranks=r['ranks'];expected=next((x['rank'] for x in ranks if x['dev']['normalized_error']<=r['threshold']),None)
    if expected!=r['selected_rank'] or not r['dense_retained'] or r['release_permitted']:
        raise ValueError('Rank admission/protection status mismatch')
    intended=expected if expected is not None else min((x['rank'] for x in ranks),key=lambda q:abs(q-16))
    if r['exploratory_rank']!=intended:raise ValueError('Unexpected exploratory rank')
    result={}
    for name,a in r['arms'].items():
        factor=a['factor'];rows=a['projection_receipts']
        if name=='dense':
            if factor is not None or rows:raise ValueError('Dense scope contaminated')
            result[name]=dict(calls=0);continue
        if (factor['rank']!=intended or factor['packed_elements']>=factor['dense_elements']
            or factor['protected_mapping_drift']>1e-5 or factor['method']!=name):
            raise ValueError('Invalid smaller protected factor receipt')
        if not rows or not all(x['dense_comparison_only'] and x['kind'] in ('bins','population') and
                  math.isfinite(x['absolute_error']) and math.isfinite(x['dense_norm']) and x['absolute_error']>=0 and x['dense_norm']>=0
                  for x in rows):raise ValueError('Incomplete real factor calls')
        if len({x['source_sha256'] for x in rows})!=1:raise ValueError('Native dense source changed')
        result[name]=dict(calls=len(rows),population_calls=sum(x['kind']=='population' for x in rows),
            packed_fraction=factor['packed_elements']/factor['dense_elements'],
            aggregate_relative_error=math.sqrt(sum(x['absolute_error']**2 for x in rows))/max(1e-12,math.sqrt(sum(x['dense_norm']**2 for x in rows))),
            max_abs=max(x['max_abs'] for x in rows))
    return dict(seed=f['seed'],selected_rank=expected,exploratory_rank=intended,arms=result)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('receipt',type=Path);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    op=gzip.open if a.receipt.suffix=='.gz' else open
    with op(a.receipt,'rt',encoding='utf-8') as f:raw=json.load(f)
    out=[audit(f) for f in raw['fixtures']]
    with a.out.open('x') as f:json.dump(dict(status='FACTOR_NATIVE_RECEIPTS_RECHECKED_NOT_ACCEPTED',fixtures=out),f,indent=2,allow_nan=False)
    print(out)
if __name__=='__main__':main()
