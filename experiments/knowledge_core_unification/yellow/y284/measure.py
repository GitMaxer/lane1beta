"""Finite-horizon gain envelope on already fitted Y282 rank8 diagnostic maps."""
import argparse,json
from pathlib import Path
import numpy as np
from .envelope import constant_bound,varying_bound,norm
from ..y279.identify import collect
from ..y282.eval import basis
from ..y281.moments import TransitionMemory
from ..y276.bank import canonical,digest
ANCHORS=(.35,.55,.75)

def run(d,receipt):
    rows,checks=collect(d);assert not checks['refused'];seed=d['capture']['seed'];fit=[r for r in rows if r['split']=='fit'];names=list(dict.fromkeys(r['source'] for r in fit))
    br=[r for r in fit if r['source'] in names[:4]];fr=[r for r in fit if r['source'] in names[4:]]
    U=basis(br,'joint',seed);l=receipt['results']['joint']['posthoc_unclipped']['ridge']
    raw={}
    for v in d['capture']['rows']:
        raw.setdefault((v['source'],v['gains'][1]),[]).append(dict(sign=v['sign'],pins=v['pins'],vector_sha=v['vectors']['sha256'],winners=v['winners']))
    A=[]
    for g in ANCHORS:
        m=TransitionMemory(d['capture']['owner_pin'],str(g),U,capacity=8)
        for r in fr:
            if r['gain']!=g:continue
            rec=digest(canonical(sorted(raw[r['source'],g],key=lambda x:x['sign'])))
            m.replace(r['source'],0,rec,r['z1'][None],r['z2'][None],expected_root=m.root)
        A.append(m.compile(l,expected_root=m.root,nonexpansive=False).A)
    naive=max(map(norm,A));res=[];comparisons=0
    for h in (1,2,3,4,8):
        bounds=[constant_bound(a,b,h,depth=4) for a,b in zip(A,A[1:])]
        upper=max(v['upper'] for v in bounds);low=max(v['lower'] for v in bounds)
        grid=0.
        for a,b in zip(A,A[1:]):
            for t in np.linspace(0,1,513):
                n=norm(np.linalg.matrix_power((1-t)*a+t*b,h))
                assert n<=upper+1e-10*max(1.,upper);grid=max(grid,n);comparisons+=1
        varied=varying_bound(A,h) if h<=4 else None
        if varied:assert upper>=grid-1e-10 and varied['upper']>=grid-1e-10
        res.append(dict(horizon=h,constant_gain_upper=upper,constant_gain_full_upper=max(1.,upper),grid_lower=grid,subdivision_sample_lower=low,
                        naive_bound=naive**h,varying=varied,intervals=bounds))
    return dict(seed=seed,ridge=l,anchor_norms=[norm(a) for a in A],anchor_spectral_radius=[float(max(abs(np.linalg.eigvals(a)))) for a in A],
                grid_comparisons=comparisons,horizons=res)

def main():
    p=argparse.ArgumentParser();p.add_argument('paths',nargs='+',type=Path);p.add_argument('--receipt',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    saved={r['seed']:r for r in json.loads(a.receipt.read_text())};out=[]
    for path in a.paths:
        d=json.loads(path.read_text());out.append(run(d,saved[d['capture']['seed']]))
    a.out.write_text(json.dumps(out,indent=2,sort_keys=True,allow_nan=False)+'\n')
    for r in out:print(r['seed'],r['anchor_norms'],[(x['horizon'],x['constant_gain_upper'],x['naive_bound'],None if x['varying'] is None else x['varying']['upper']) for x in r['horizons']])
if __name__=='__main__':main()
