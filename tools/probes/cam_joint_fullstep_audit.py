"""Recheck optimistic full-native-step support bounds from Phase XIII receipts.

Unlike the actual auxiliary request at the hypothetical projected base,
this certificate uses the real pre-update mixed pair deficits and the
*entire* permitted native projector step. It assumes the ideal exact Q complement and ignores the final wave
radius; it does not certify near-boundary effects of source rounding
or positive allowed protection drift, and never certifies feasibility.
"""
from __future__ import annotations
import argparse
import gzip
import json
from pathlib import Path
import math
import numpy as np


def fullstep_witness(row,margin=.05):
    j=row['joint'];G=np.asarray(j['projected_gram'],dtype=np.float64)
    b=margin-np.asarray(j['actual_pre_margins'],dtype=np.float64)
    R=math.sqrt(2.)*float(row['native_requested_norm'])
    if (G.shape!=(2,2) or b.shape!=(2,) or not np.isfinite(G).all() or not np.isfinite(b).all()
        or not math.isfinite(R) or R<0 or not math.isfinite(margin) or margin<0 or not np.allclose(G,G.T,atol=1e-12,rtol=0)
        or np.linalg.eigvalsh(G).min() < -1e-10*max(1.,np.linalg.norm(G))):
        raise ValueError('Malformed native pair Gram receipt')
    # Stored FP64 Gram arithmetic is near-PSD but not exact interval
    # arithmetic. Inflate the support before claiming a positive bound.
    matrix_guard=1e-12*max(1.,float(np.linalg.norm(G)))
    def at(p):
        l=np.array([p,1.-p]);v=float(l@b)
        upper=R*math.sqrt(max(0.,float(l@G@l))+matrix_guard)
        tol=1e-9*max(1.,abs(v),upper,float(np.max(np.abs(b))))
        return v-upper-tol,p,v,upper,tol
    lo,hi=0.,1.;best=max(at(0.),at(1.),at(.5),key=lambda q:q[0])
    for _ in range(36):
        p=lo+(hi-lo)/3.;q=hi-(hi-lo)/3.;u,v=at(p),at(q);best=max(best,u,v,key=lambda w:w[0])
        if u[0]<v[0]:lo=p
        else:hi=q
    best=max(best,at((lo+hi)*.5),key=lambda q:q[0])
    l,p,v,s,t=best
    return dict(lambda_values=[p,1-p],weighted_deficit=v,support_upper_bound=s,
                gram_guard=matrix_guard,arithmetic_guard=t,slack_lower_bound=max(0.,l),
                full_native_step_infeasible=l>0,optimistic_full_step_radius=R,
                pairwise_margin=margin,ideal_exact_protection=True,actual_pre_margins=j['actual_pre_margins'])


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('receipt',type=Path);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args(argv)
    if a.out.exists() or a.out.is_symlink():p.error('Unused output required')
    op=gzip.open if a.receipt.suffix=='.gz' else open
    with op(a.receipt,'rt',encoding='utf-8') as f:raw=json.load(f)
    result=[]
    for fixture in raw['fixtures']:
        for name,arm in fixture['arms'].items():
            for r in arm['training']['axis']['rows']:
                if r.get('joint') is None:continue
                result.append(dict(seed=fixture['seed'],arm=name,pair_index=r['pair_index'],position=r['position'],**fullstep_witness(r)))
    with a.out.open('x',encoding='utf-8') as out:json.dump(dict(status='OPTIMISTIC_FULL_STEP_NECESSARY_BOUND_NOT_ACCEPTANCE',rows=result,release_permitted=False),out,indent=2,allow_nan=False)
    print(len(result),sum(r['full_native_step_infeasible'] for r in result))
if __name__=='__main__':main()
