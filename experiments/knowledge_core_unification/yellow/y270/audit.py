"""Independent SVD response reconstruction and score audit of Y270."""
from __future__ import annotations
import argparse,json
from pathlib import Path
import numpy as np
from ..y268.audit import verify,decode

GAINS=[.35,.55,.75]
LAMBDAS=(.01,.1,1.,10.)
MODES=('candidate','shared','sham','nearest','mean','identity')


def records(c,width,split):
    result=[]
    for r in c['rows']:
        if r['split']!=split:continue
        v=decode(r['vectors']).astype(float)
        def feature(i):
            return v[i+3] if width==256 else np.concatenate((v[i+1],v[i+3]))
        result.append((r['source'],feature(0),r['gains'][1],feature(4)))
    return result


def direct_fit(x,y,l,mode):
    mu=x.mean(axis=0);A=x-mu;D=y-x
    scale=max(np.linalg.norm(A)**2/len(A),1e-12)
    b=D.mean(axis=1)
    target=D-b[:,None,:]
    if mode=='sham':target=target[:,[(i-7)%len(A) for i in range(len(A))]]
    if mode=='shared':target=np.repeat(target.mean(axis=0)[None],3,axis=0)
    if mode in ('mean','identity'):target[:]=0
    U,s,V=np.linalg.svd(A,full_matrices=False)
    W=np.stack([(V.T*(s/(s*s+l*scale)))@(U.T@t) for t in target])
    def read(q,g,anchor_only=False):
        if mode=='identity':return q.copy()
        p=q+b+np.stack([(q-mu)@w for w in W])
        if mode=='nearest' and not anchor_only:return p[int(np.argmin([abs(g-v) for v in GAINS]))]
        return np.array([np.interp(g,GAINS,z) for z in p.T])
    return read


def scored(fn,points):
    return [float(np.sum((fn(x,g)-y)**2)/len(y)) for _,x,g,y in points]


def audit(c,receipt):
    native=verify(c);assert receipt['seed']==native['seed']
    all_results=[]
    for r in receipt['results']:
        w=r['width'];fit=records(c['capture'],w,'fit');val=records(c['capture'],w,'val')
        cal=records(c['capture'],w,'gaincal');held=records(c['capture'],w,'held')
        # Original implementation sorts by source insertion then gain; reconstruct that order.
        grouped={}
        for s,x,g,y in fit:grouped.setdefault(s,{})[g]=(x,y)
        x=np.stack([next(iter(v.values()))[0] for v in grouped.values()])
        y=np.stack([np.stack([v[g][1] for v in grouped.values()]) for g in GAINS])
        table={};max_delta=0.
        for mode in MODES:
            data=r['results'][mode]
            if mode!='nearest':
                grid=[float(np.mean(scored(direct_fit(x,y,l,mode),val))) for l in LAMBDAS]
                np.testing.assert_allclose(grid,data['anchor_validation_grid'],atol=2e-10,rtol=1e-9)
                # Independent numerical tie-breaking for invariant mean/identity
                # is not meaningful; selected ridge must attain grid minimum.
                assert abs(grid[LAMBDAS.index(data['ridge'])]-min(grid))<2e-10
            else:assert data['ridge']==r['results']['candidate']['ridge']
            fn=direct_fit(x,y,data['ridge'],mode);table[mode]={}
            for label,points in (('anchor_validation',val),('intermediate',cal),('held_first_diagnostic',held)):
                case=scored(fn,points);m=float(np.mean(case))
                np.testing.assert_allclose(case,data[label]['case_mse'],atol=2e-10,rtol=1e-9)
                max_delta=max(max_delta,abs(m-data[label]['mse']))
                np.testing.assert_allclose(m,data[label]['mse'],atol=2e-10,rtol=1e-9)
                table[mode][label]=m
        control=[m for m in MODES if m!='candidate']
        # Use original scores only to distinguish numerically indistinguishable gates.
        gate=all(r['results']['candidate']['intermediate']['mse']<r['results'][m]['intermediate']['mse'] for m in control)
        gate2=all(r['results']['candidate']['held_first_diagnostic']['mse']<r['results'][m]['held_first_diagnostic']['mse'] for m in control)
        assert r['intermediate_gate']==gate and r['held_gate']==(gate and gate2) and r['rollout_qualified'] is False
        all_results.append(dict(width=w,max_mse_delta=max_delta,gate=gate,held_gate=gate and gate2,table=table))
    return dict(seed=receipt['seed'],native=native,results=all_results)


def main():
    p=argparse.ArgumentParser();p.add_argument('capture',type=Path);p.add_argument('receipt',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    receipts=json.loads(a.receipt.read_text()); cap=json.loads(a.capture.read_text()); out=audit(cap,next(r for r in receipts if r['seed']==cap['capture']['seed']))
    a.out.write_text(json.dumps(out,indent=2,sort_keys=True,allow_nan=False)+'\n')
    print(json.dumps({k:v for k,v in out.items() if k!='native'},indent=2))
if __name__=='__main__':main()
