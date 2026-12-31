"""Independent SVD ridge and affine rollout reconstruction from physical receipts."""
import argparse,json
from pathlib import Path
import numpy as np
from .receipts import paired
from ..y270.identify import ANCHORS,LAMBDAS

def solve(x,y,l):
    scale=max(np.linalg.norm(x)**2/len(x),1e-12);U,s,V=np.linalg.svd(x,full_matrices=False)
    return (V.T*(s/(s*s+l*scale)))@(U.T@y)

def model(rows,mode,l):
    ps=[];d=len(rows[0]['z'][0])
    for g in ANCHORS:
        a=[r for r in rows if r['gain']==g]
        if mode=='direct':
            X=np.array([r['input'] for r in a]);Y=np.array([r['z'][1:3].reshape(-1) for r in a])
        else:
            X=np.array([r['z'][:2] for r in a]).reshape(-1,d)
            Y=np.array([r['z'][1:3]-r['z'][:2] for r in a]).reshape(-1,d)
        mx=X.mean(0);my=Y.mean(0);xc=X-mx;yc=Y-my
        if mode=='sham':yc=yc.reshape(len(a),2,d)[[(i-5)%len(a) for i in range(len(a))]].reshape(-1,d)
        ps.append((mx,my,xc,yc))
    shared=solve(np.vstack([v[2] for v in ps]),np.vstack([v[3] for v in ps]),l) if mode in ('shared','shared_clipped') else None
    mat=[];bias=[]
    for mx,my,x,y in ps:
        if mode=='direct':
            A=solve(x,y,l);b=my-mx@A
        else:
            if mode in ('mean','identity'):A=np.eye(d)
            elif shared is not None:A=np.eye(d)+shared
            else:A=np.eye(d)+solve(x,y,l)
            if mode in ('candidate','shared_clipped'):
                U,s,V=np.linalg.svd(A,full_matrices=False);A=U@np.diag(np.minimum(s,1.))@V
            b=np.zeros(d) if mode=='identity' else mx+my-mx@A
        mat.append(A);bias.append(b)
    def predict(r,teacher):
        g=r['gain'];z=r['z']
        if mode=='nearest':
            k=int(np.argmin(abs(ANCHORS-g)));A=mat[k];b=bias[k]
        else:
            i=min(1,max(0,int(np.searchsorted(ANCHORS,g,side='right')-1)));w=(g-ANCHORS[i])/(ANCHORS[i+1]-ANCHORS[i])
            A=mat[i]*(1-w)+mat[i+1]*w;b=bias[i]*(1-w)+bias[i+1]*w
        if mode=='direct':
            p=(r['input']@A+b).reshape(2,d);return np.vstack((p,2*p[1]-p[0]))
        if teacher:return z[:3]@A+b
        q=z[0];out=[]
        if mode=='velocity':
            delta=q@A+b-q;return np.array([q+j*delta for j in (1,2,3)])
        for i in range(3):q=q@A+b;out.append(q)
        if mode in ('candidate','shared_clipped'):assert np.linalg.norm(A,2)<=1+1e-10
        return np.array(out)
    return predict,[float(np.linalg.norm(m,2)) for m in mat]

def audit(d,receipt):
    rows,checks=paired(d);assert checks==receipt['checks']
    r=receipt['evaluation']
    if r['status']=='phase_refused':assert checks['refused'];return dict(seed=receipt['seed'],status='refused')
    by={p:[x for x in rows if x['split']==p] for p in ('fit','val','gaincal','held')}
    largest=0.;n=0
    for m,v in r['results'].items():
        grid=[]
        for l in LAMBDAS:
            f,_=model(by['fit'],m,l);grid.append(float(np.mean([np.mean((f(x,True)[:2]-x['z'][1:3])**2) for x in by['val']])))
        np.testing.assert_allclose(grid,v['val_grid'],atol=2e-10,rtol=1e-7)
        assert grid[LAMBDAS.index(v['ridge'])]<=min(grid)+2e-10
        f,norm=model(by['fit'],m,v['ridge']);np.testing.assert_allclose(norm,v['anchor_operator_norms'],atol=1e-8,rtol=1e-7)
        for part in ('gaincal','held'):
            for teacher,t in ((True,'teacher'),(False,'rollout')):
                e=np.stack([np.mean((f(x,teacher)-x['z'][1:])**2,axis=1) for x in by[part]])
                np.testing.assert_allclose(e,v[part][t]['case_mse'],atol=2e-10,rtol=1e-7)
                np.testing.assert_allclose(e.mean(0),v[part][t]['horizon_mse'],atol=2e-10,rtol=1e-7)
                largest=max(largest,float(np.max(abs(e-v[part][t]['case_mse']))));n+=e.size
    def gate(p):
        a=r['results']['candidate'][p]['rollout']
        return all(a['mse']<v[p]['rollout']['mse'] and a['horizon_mse'][2]<v[p]['rollout']['horizon_mse'][2] for m,v in r['results'].items() if m!='candidate')
    assert gate('gaincal')==r['intermediate_gate'] and (gate('gaincal') and gate('held'))==r['held_gate']
    return dict(seed=receipt['seed'],comparisons=n,max_mse_delta=largest,intermediate_gate=r['intermediate_gate'],held_gate=r['held_gate'])

def main():
    p=argparse.ArgumentParser();p.add_argument('paths',nargs='+',type=Path);p.add_argument('--receipt',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    saved={r['seed']:r for r in json.loads(a.receipt.read_text())};out=[]
    for path in a.paths:
        d=json.loads(path.read_text());out.append(audit(d,saved[d['capture']['seed']]))
    print(out);a.out.write_text(json.dumps(out,indent=2,sort_keys=True,allow_nan=False)+'\n')
if __name__=='__main__':main()
