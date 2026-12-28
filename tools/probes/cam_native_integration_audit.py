"""Recheck joint scope receipts without fitting on the reserve observations."""
from __future__ import annotations
import argparse,gzip,json,math
from pathlib import Path
import numpy as np
from tools.probes.cam_native_phase20 import load_rule,RULE_SHA

def audit(f):
    r=f['integration'];rule=load_rule()
    if r['rule_evidence_sha256']!=RULE_SHA or not r['dense_retained'] or r['release_permitted'] or not f['initial_restored'] or f['replay_preflight']['swr_executed']:
        raise ValueError('Unsafe integration receipt')
    rank=next((x['rank'] for x in r['ranks'] if x['dev']['normalized_error']<=r['threshold']),None)
    if rank!=r['selected_rank']:raise ValueError('Invalid dev rank choice')
    result={}
    for name,a in r['arms'].items():
        factor=a['factor'];projection=a['projection_receipts'];ca3=a['adaptive_ca3_receipts']
        if name.startswith('dense') or rank is None:
            if factor is not None or projection:raise ValueError('Unexpected factor activation')
        else:
            if factor['rank']!=rank or factor['packed_elements']>=factor['dense_elements'] or factor['protected_mapping_drift']>1e-5 or not projection:
                raise ValueError('Invalid factor activation')
        if name.endswith('nominal') and ca3:raise ValueError('Nominal CA3 activated policy')
        for q in ca3:
            x=np.asarray(q['feature_rows'],dtype=np.float64)[:,None,:];step,calc=rule.choose(x)
            if (not q['target_blind'] or not q['extra_trajectory_computation'] or len(x)!=q['nominal_steps']
                or int(step[0])!=q['selected_step'] or not np.allclose(calc['score'],q['score'],atol=1e-12,rtol=0.)):
                raise ValueError('CA3 rule selection mismatch')
        if projection and (len({q['source_sha256'] for q in projection})!=1 or not all(q['dense_comparison_only'] for q in projection)):
            raise ValueError('Factor source changed or hidden dense substitution')
        error=math.sqrt(sum(q['absolute_error']**2 for q in projection))/max(1e-12,math.sqrt(sum(q['dense_norm']**2 for q in projection))) if projection else None
        result[name]=dict(ca3_reads=len(ca3),factor_calls=len(projection),population_factor_calls=sum(q['kind']=='population' for q in projection),relative_factor_error=error)
    return dict(seed=f['seed'],arms=result,replay=f['replay_preflight'])

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('receipt',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    op=gzip.open if a.receipt.suffix=='.gz' else open
    with op(a.receipt,'rt',encoding='utf-8') as f:raw=json.load(f)
    result=[audit(f) for f in raw['fixtures']]
    with a.out.open('x') as out:json.dump(dict(status='INTEGRATED_NATIVE_RECEIPTS_RECHECKED_NOT_ACCEPTED',fixtures=result,release_permitted=False),out,indent=2,allow_nan=False)
    print(result)
if __name__=='__main__':main()
