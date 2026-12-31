"""Independent SVD fit and recursive comparison for fixed phase event model."""
import argparse,json
from pathlib import Path
import numpy as np
from .receipts import paired
from ..y270.identify import ANCHORS,LAMBDAS
from ..y280.audit import solve
def fit(rows,mode,l):
    rr=[[v for v in rows if v['gain']==g] for g in ANCHORS];d=rows[0]['z'].shape[1]
    maps={};norms={}
    phased=mode in ('phase','phase_clipped','phase_shared','phase_sham','phase_mean')
    if mode=='direct':
        for i,a in enumerate(rr):
            x=np.stack([r['input'] for r in a]);y=np.stack([r['z'][1:6].ravel() for r in a]);mx=x.mean(0);my=y.mean(0);M=solve(x-mx,y-my,l)
            maps[i,0]=(M,my-mx@M)
    else:
        for ph in (range(3) if phased else (0,)):
            allstats=[]
            for a in rr:
                data=[(r['z'][k],r['z'][k+1]-r['z'][k]) for j,r in enumerate(a) for k in range(5) if not phased or (k+(j%3 if mode=='phase_sham' else 0))%3==ph]
                x=np.stack([x for x,_ in data]);y=np.stack([y for _,y in data]);mx=x.mean(0);my=y.mean(0)
                allstats.append((mx,my,x-mx,y-my))
            shared=solve(np.vstack([s[2] for s in allstats]),np.vstack([s[3] for s in allstats]),l) if mode in ('phase_shared','stationary_shared') else None
            for i,(mx,my,x,y) in enumerate(allstats):
                if mode in ('identity','phase_mean'):M=np.eye(d)
                else:M=np.eye(d)+(shared if shared is not None else solve(x,y,l))
                if mode in ('phase_clipped','stationary_clipped'):
                    U,s,V=np.linalg.svd(M,full_matrices=False);M=U@np.diag(np.minimum(s,1.))@V
                maps[i,ph]=(M,np.zeros(d) if mode=='identity' else mx+my-mx@M)
                norms[f'{i}:{ph}']=float(np.linalg.norm(M,2))
    def predict(r,teacher):
        z=r['z'];g=r['gain'];i=min(1,max(0,int(np.searchsorted(ANCHORS,g,side='right')-1)));w=(g-ANCHORS[i])/(ANCHORS[i+1]-ANCHORS[i])
        def step(x,p):
            if not phased:p=0
            A,b=maps[i,p];C,e=maps[i+1,p];return (1-w)*(x@A+b)+w*(x@C+e)
        if mode=='direct':
            p=step(r['input'],0).reshape(5,d);return np.vstack((p,p[2],p[3]))
        out=[z[0]]
        for k in range(7):
            if mode=='repeat3' and k>=2:pred=z[k-2] if teacher else out[k-2]
            else:pred=step(z[k] if teacher else out[-1],k%3)
            out.append(pred)
        return np.stack(out[1:])
    return predict,norms
def audit(d,receipt):
    rows,checks=paired(d);assert checks==receipt['checks'];r=receipt['evaluation']
    if r['status']=='phase_refused':assert checks['refused'];return dict(seed=receipt['seed'],status='refused')
    by={p:[x for x in rows if x['split']==p] for p in ('fit','val','gaincal','held')}
    largest=0.;n=0
    for m,v in r['results'].items():
        grid=[]
        for l in LAMBDAS:
            f,_=fit(by['fit'],m,l);grid.append(float(np.mean([np.mean((f(x,True)[:5]-x['z'][1:6])**2) for x in by['val']])))
        np.testing.assert_allclose(grid,v['val_grid'],atol=2e-10,rtol=1e-7)
        assert grid[LAMBDAS.index(v['ridge'])]<=min(grid)+2e-10
        f,norm=fit(by['fit'],m,v['ridge']);assert set(norm)==set(v['norms'])
        for k,z in norm.items():np.testing.assert_allclose(z,v['norms'][k],atol=1e-8,rtol=1e-7)
        for part in ('gaincal','held'):
            for teacher,t in ((True,'teacher'),(False,'rollout')):
                e=np.stack([np.mean((f(x,teacher)-x['z'][1:])**2,axis=1) for x in by[part]])
                np.testing.assert_allclose(e,v[part][t]['case_mse'],atol=2e-10,rtol=1e-7)
                np.testing.assert_allclose(e.mean(0),v[part][t]['horizon_mse'],atol=2e-10,rtol=1e-7)
                largest=max(largest,float(np.max(abs(e-v[part][t]['case_mse']))));n+=e.size
    def gate(p):
        a=r['results']['phase'][p]['rollout'];return all(a['mse']<v[p]['rollout']['mse'] and a['time_held_mse']<v[p]['rollout']['time_held_mse'] for k,v in r['results'].items() if k!='phase')
    assert gate('gaincal')==r['intermediate_gate'] and (gate('gaincal') and gate('held'))==r['held_gate']
    return dict(seed=receipt['seed'],comparisons=n,max_mse_delta=largest,held_gate=r['held_gate'])
def main():
    p=argparse.ArgumentParser();p.add_argument('paths',nargs='+',type=Path);p.add_argument('--receipt',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    saved={r['seed']:r for r in json.loads(a.receipt.read_text())};out=[]
    for path in a.paths:
        d=json.loads(path.read_text());out.append(audit(d,saved[d['capture']['seed']]))
    print(out);a.out.write_text(json.dumps(out,indent=2,sort_keys=True,allow_nan=False)+'\n')
if __name__=='__main__':main()
