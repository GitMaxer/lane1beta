"""Recompute detached model scores from source-paired native receipts by primal SVD."""
import argparse,json
from pathlib import Path
import numpy as np
from .identify import paired
from ..y270.audit import direct_fit
from ..y270.identify import ANCHORS,LAMBDAS

def rectangular(x,y,l):
    mu=x.mean(0);A=x-mu;D=y-y.mean(1)[:,None,:]
    U,s,V=np.linalg.svd(A,full_matrices=False)
    scale=max(np.linalg.norm(A)**2/len(A),1e-12)
    W=np.stack([(V.T*(s/(s*s+l*scale)))@(U.T@v) for v in D])
    def predict(q,g):
        t=y.mean(1)+np.stack([(q-mu)@w for w in W])
        return np.array([np.interp(g,ANCHORS,v) for v in t.T])
    return predict

def verify(raw,receipt):
    rows,checks=paired(raw);assert receipt['checks']==checks
    r=receipt['evaluation']
    if r['status']=='phase_refused':
        assert checks['admitted']<checks['pairs'];return dict(seed=receipt['seed'],status='phase_refused',checks=checks)
    groups={}
    for v in rows:
        if v['split']=='fit':groups.setdefault(v['source'],{})[v['gain']]=v
    x=np.stack([next(iter(v.values()))['x'] for v in groups.values()])
    u=np.stack([next(iter(v.values()))['input'] for v in groups.values()])
    y=np.stack([np.stack([v[g]['y'] for v in groups.values()]) for g in ANCHORS])
    beta=np.sum(y*x,axis=(1,2))/max(float(np.sum(x*x)),1e-30)
    def score(f,split,key):
        return [float(np.sum((f(a[key],a['gain'])-a['y'])**2)/len(a['y'])) for a in rows if a['split']==split]
    err=0.;comparisons=0
    for mode,data in r['results'].items():
        key='input' if mode=='direct_input' else 'x'
        def make(l):return rectangular(u,y,l) if mode=='direct_input' else direct_fit(x,y,l,mode)
        if mode=='fixed_gain':f=lambda q,g:q*g/.2
        elif mode=='fit_scalar':f=lambda q,g:q*np.interp(g,ANCHORS,beta)
        else:
            f=make(data['ridge'] if 'ridge' in data else r['results']['candidate']['ridge'])
            if 'val_grid' in data:
                grid=[float(np.mean(score(make(l),'val',key))) for l in LAMBDAS]
                np.testing.assert_allclose(grid,data['val_grid'],atol=2e-10,rtol=1e-9)
                assert abs(grid[LAMBDAS.index(data['ridge'])]-min(grid))<2e-10
        for split in ('val','gaincal','held'):
            z=score(f,split,key);zz=data[split]['case_mse']
            np.testing.assert_allclose(z,zz,atol=2e-10,rtol=1e-9)
            np.testing.assert_allclose(np.mean(z),data[split]['mse'],atol=2e-10,rtol=1e-9)
            err=max(err,float(np.max(np.abs(np.array(z)-zz))));comparisons+=len(z)
    gate=all(r['results']['candidate']['gaincal']['mse']<v['gaincal']['mse'] and r['results']['candidate']['held']['mse']<v['held']['mse'] for k,v in r['results'].items() if k!='candidate')
    assert gate==r['gate']
    return dict(seed=receipt['seed'],status='audited',case_comparisons=comparisons,max_mse_delta=err,gate=gate,checks=checks)

def main():
    p=argparse.ArgumentParser();p.add_argument('capture',type=Path);p.add_argument('receipt',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    raw=json.loads(a.capture.read_text());r=next(r for r in json.loads(a.receipt.read_text()) if r['seed']==raw['capture']['seed'])
    out=verify(raw,r);a.out.write_text(json.dumps(out,indent=2,sort_keys=True,allow_nan=False)+'\n');print(out)
if __name__=='__main__':main()
