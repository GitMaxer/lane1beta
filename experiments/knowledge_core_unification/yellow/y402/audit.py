"""Evaluate robust schedules on actual source-disjoint archived physical counts.
Held trajectories are comparators only; no new native event implied.
"""
from __future__ import annotations
import argparse,json
from pathlib import Path
import numpy as np
from ..y381.receipt import unpack
from ..y395.profile import conservative
from .robust import robust

def schedule(r):
    z=np.array([[int(unpack(row['lanes']['spikes'])[i].sum()) for i in range(2)] for row in r['rows']],dtype=np.int64)
    if z.shape!=(8,2):raise ValueError('schedule receipt')
    return z

def evaluate(c):
    a=c['arms']['factor'];s=a['probe_subjects']
    p={r['source']:schedule(r) for r in a['prototypes'] if r['mode']=='keyed'}
    h={r['source']:schedule(r) for r in a['read'] if r['mode']=='keyed'}
    if set(p)!=set(s) or set(h)!=set(s):raise ValueError('missing fit or held source')
    rows=[]
    for key in s:
        f=np.stack([p[z] for z in s if z!=key]);b=conservative(f)
        np.testing.assert_array_equal(b,a['budgets'][key]);r,cert=robust(f,b)
        rows.append(dict(source=key,fit_sources=[z for z in s if z!=key],baseline=b.tolist(),robust=r.tolist(),certificate=cert,baseline_held_L1=int(abs(h[key]-b).sum()),robust_held_L1=int(abs(h[key]-r).sum()),held_total=int(h[key].sum()),scheduled_total=int(r.sum()),baseline_exact=int((b==h[key]).sum()),robust_exact=int((r==h[key]).sum())))
    return dict(seed=c['manifest']['seed'],scope='archived counts only; no new native trajectory',rows=rows)

def main():
    p=argparse.ArgumentParser();p.add_argument('paths',nargs='+',type=Path);p.add_argument('--out',required=True,type=Path);a=p.parse_args()
    r=[evaluate(json.loads(x.read_text())['capture']) for x in a.paths];a.out.write_text(json.dumps(r,sort_keys=True,allow_nan=False,indent=2)+'\n')
if __name__=='__main__':main()
