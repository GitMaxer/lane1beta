"""Recheck causal occurrence ledger and bounded residual debt from Phase XIV receipts."""
from __future__ import annotations
import argparse
import gzip
import json
import math
from pathlib import Path


def audit_fixture(fixture):
    pairs=fixture['baseline']['calibration']['train_pairs']
    n=len(pairs)
    if n!=12:raise ValueError('Expected fixed two-visit study inventory')
    result=[]
    for arm,record in fixture['arms'].items():
        if arm not in ('joint_memory','joint_memory_rotated'):continue
        train=record['training'];credit={(r['pair_index'],r['position']):r for r in train['credit_receipts']}
        seen={};debt={};visits={};last={};rows=[]
        for r in train['axis']['rows']:
            if not (r['step_cap_met'] and r['wave_radius_met'] and r['protected_drift_met']):raise ValueError('Native cap receipt failed')
            j=r['joint']
            if j is None:continue
            mem=j['memory'];slot=(r['pair_index'],r['position']);c=credit[slot]
            occurrence=slot[0]//2
            idx=occurrence if occurrence<n else 2*n-1-occurrence
            if not 0<=idx<n:raise ValueError('Invalid occurrence')
            key=pairs[idx]['pair_id'];side=c['kind'];other='stop' if side=='continue' else 'continue'
            tick=mem['physical_tick'];prev=seen.get((key,other))
            want=debt.get(key,0.);after=.5*want+.5*min(1.,max(j['actual_residual_deficits']))
            def close(a,b):return math.isclose(a,b,abs_tol=1e-12,rel_tol=0.)
            if (not c['updated'] or not c['native_event'] or not c['matched_fork']
                or c['raw_logits_sha256']!=r['raw_logits_sha256']
                or tick!=c['physical_tick_ids'][-1] or tick<=last.get(key,-1)
                or mem['visit']!=visits.get(key,0)+1 or mem['partner_tick']!=prev
                or mem['partner_kind']!=('calibration' if prev is None else 'prior_live')
                or mem['partner_age']!=(None if prev is None else tick-prev)
                or not close(mem['debt_before'],want) or not close(mem['debt_after'],after)
                or not close(mem['auxiliary_share'],.5+.4*want)
                or not close(j['radius'],math.sqrt(2.)*r['native_requested_norm']*mem['auxiliary_share'])
                or (prev is None and j['cached_partner_sha256']!=r['balance']['cached_partner_sha256'])):
                raise ValueError('Broken physical pair-memory receipt')
            seen[(key,side)]=tick;last[key]=tick;visits[key]=mem['visit'];debt[key]=after
            rows.append(dict(pair_id=key,side=side,pair_index=slot[0],position=slot[1],
                             physical_tick=tick,partner_tick=prev,partner_age=mem['partner_age'],
                             debt_before=want,debt_after=after,share=mem['auxiliary_share']))
        result.append(dict(seed=fixture['seed'],arm=arm,events=len(rows),prior_live=sum(r['partner_tick'] is not None for r in rows),
                           pairs_with_four_receipt_visits=sum(v==4 for v in visits.values()),rows=rows))
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('receipt',type=Path);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    op=gzip.open if a.receipt.suffix=='.gz' else open
    with op(a.receipt,'rt',encoding='utf-8') as f:raw=json.load(f)
    rows=[r for fixture in raw['fixtures'] for r in audit_fixture(fixture)]
    with a.out.open('x',encoding='utf-8') as f:json.dump(dict(status='CAUSAL_RECEIPT_LINKS_RECHECKED_NOT_ACCEPTED',rows=rows,release_permitted=False),f,indent=2,allow_nan=False)
    print([(r['seed'],r['arm'],r['events'],r['prior_live']) for r in rows])
if __name__=='__main__':main()
