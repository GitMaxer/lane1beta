"""Recheck immutable trained rule selections on observed CA3 feature receipts."""
from __future__ import annotations
import argparse,gzip,json
from dataclasses import replace
from pathlib import Path
import numpy as np
from ziwago.research.cam_adaptive_ca3 import AdaptiveCA3Rule,FEATURES

def audit(raw):
    spec=dict(raw['rule'])
    for k in ('mean','scale','weight'):spec[k]=tuple(spec[k])
    rule=AdaptiveCA3Rule(**spec);fallback=replace(rule,weight=(0.,)*len(FEATURES),fallback_step=raw['fixed_global'],advantage=0.)
    cell={tuple(r['cell']):r['step'] for r in raw['fixed_cell_dev']}
    counts={}
    def check(name,rows,policy,*,actual_metrics):
        for r in rows:
            x=np.asarray(r['feature_rows'],dtype=np.float64)[:,None,:]
            step,d=policy.choose(x)
            if (not r['target_blind'] or not r['extra_trajectory_computation'] or len(x)!=r['nominal_steps']
                or int(step[0])!=r['selected_step'] or not np.allclose(d['score'],r['score'],atol=1e-12,rtol=0.)
                or (actual_metrics and r['metrics']['n_steps']!=r['selected_step'])):
                raise ValueError('CA3 read receipt rule mismatch')
        counts[name]=counts.get(name,0)+len(rows)
    for r in raw['test']:
        for name,policy in (('adaptive',rule),('fixed_global',fallback),('fixed_cell_dev',replace(fallback,fallback_step=cell[tuple(r['cell'])]))):
            check(name,r['arms'][name]['receipts'],policy,actual_metrics=True)
    for f in raw['language']:
        for name,policy in (('adaptive',rule),('fixed_global',fallback)):
            check('language_'+name,f['arms'][name]['ca3_read_receipts'],policy,actual_metrics=False)
    return dict(status='RECEIPT_RULE_RECHECKED_NOT_ACCEPTED',counts=counts,release_permitted=False)
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('receipt',type=Path);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    op=gzip.open if a.receipt.suffix=='.gz' else open
    with op(a.receipt,'rt',encoding='utf-8') as f:r=audit(json.load(f))
    with a.out.open('x') as out:json.dump(r,out,indent=2,allow_nan=False)
    print(r)
if __name__=='__main__':main()
