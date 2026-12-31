"""Independent SVD reconstruction of Y279 per-anchor and shared predictions."""
import argparse,json
from pathlib import Path
import numpy as np
from .identify import collect
from ..y270.identify import ANCHORS,LAMBDAS
def features(r,m):
    if m in ('history','shared','sham'):return np.concatenate([r['z0'],r['z1']])
    if m=='input_last':return np.concatenate([r['input'],r['z1']])
    if m=='direct':return r['input']
    return r['z1']
def fit(rows,mode,l):
    ps=[]
    for g in ANCHORS:
        a=[r for r in rows if r['gain']==g]
        X=np.array([features(r,mode) for r in a]);Y=np.array([r['z2'] if mode=='direct' else r['z2']-r['z1'] for r in a])
        if mode=='sham':X[:,:256]=X[[(i-5)%len(X) for i in range(len(X))],:256]
        mx=X.mean(0);my=Y.mean(0);ps.append((mx,my,X-mx,Y-my))
    def solve(x,y):
        if mode in ('mean','identity'):return np.zeros((x.shape[1],y.shape[1]))
        s=max(np.linalg.norm(x)**2/len(x),1e-12);U,sv,V=np.linalg.svd(x,full_matrices=False)
        return (V.T*(sv/(sv*sv+l*s)))@(U.T@y)
    if mode=='shared':
        b=solve(np.concatenate([t[2] for t in ps]),np.concatenate([t[3] for t in ps]))
        weights=[b]*3
    else:weights=[solve(t[2],t[3]) for t in ps]
    def predict(r):
        if mode=='identity':return r['z1']
        x=features(r,mode);y=np.stack([m[1]+(x-m[0])@w for m,w in zip(ps,weights)])
        p=np.array([np.interp(r['gain'],ANCHORS,v) for v in y.T])
        return p if mode=='direct' else r['z1']+p
    return predict
def verify(d,receipt):
    rows,checks=collect(d);assert checks==receipt['checks']
    r=receipt['evaluation']
    if r['status']=='phase_refused':assert checks['refused'];return dict(seed=receipt['seed'],status='refused')
    by={p:[x for x in rows if x['split']==p] for p in ('fit','val','gaincal','held')}
    n=0;worst=0.
    def score(f,split):
        return [float(np.mean((f(x)-x['z2'])**2)) for x in by[split]]
    for m,v in r['results'].items():
        grid=[float(np.mean(score(fit(by['fit'],m,l),'val'))) for l in LAMBDAS]
        np.testing.assert_allclose(grid,v['val_grid'],atol=2e-12,rtol=1e-8)
        assert grid[LAMBDAS.index(v['ridge'])]<=min(grid)+2e-12
        model=fit(by['fit'],m,v['ridge'])
        for split in ('val','gaincal','held'):
            z=np.array(score(model,split));np.testing.assert_allclose(z,v[split]['cases'],atol=2e-12,rtol=1e-8)
            worst=max(worst,float(np.max(abs(z-v[split]['cases']))));n+=len(z)
    gate=all(r['results']['history']['gaincal']['mse']<v['gaincal']['mse'] and r['results']['history']['held']['mse']<v['held']['mse'] for k,v in r['results'].items() if k!='history')
    assert gate==r['gate']
    return dict(seed=receipt['seed'],comparisons=n,max_mse_delta=worst,gate=gate)
def main():
    p=argparse.ArgumentParser();p.add_argument('paths',nargs='+',type=Path);p.add_argument('--receipt',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    saved={r['seed']:r for r in json.loads(a.receipt.read_text())};out=[]
    for path in a.paths:
        d=json.loads(path.read_text());out.append(verify(d,saved[d['capture']['seed']]))
    print(out);a.out.write_text(json.dumps(out,indent=2,sort_keys=True,allow_nan=False)+'\n')
if __name__=='__main__':main()
