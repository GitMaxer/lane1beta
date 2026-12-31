"""Independent phase-scale and SVD affine rollout checks on actual receipts."""
import argparse,json
from pathlib import Path
import numpy as np
from ..y280.receipts import paired
from ..y280.audit import model
from ..y270.identify import ANCHORS,LAMBDAS
def verify(d,receipt):
    rows,checks=paired(d);assert checks==receipt['checks'];r=receipt['evaluation']
    if r['status']=='phase_refused':assert checks['refused'];return dict(seed=receipt['seed'],status='refused')
    by={p:[x for x in rows if x['split']==p] for p in ('fit','val','gaincal','held')}
    ls=[]
    for g in ANCHORS:
        f=[x['z'] for x in by['fit'] if x['gain']==g]
        l=np.log([max(np.sqrt(sum(float(v[j]@v[j]) for v in f)/len(f)),1e-12) for j in range(3)])
        ls.append(np.r_[l,(3*l[2]-l[0])/2])
    ls=np.array(ls);np.testing.assert_allclose(ls,r['log_scales'],atol=2e-12)
    np.testing.assert_allclose(np.exp(ls[:,1:]-ls[:,:1]).max(0),r['fixed_gain_max_rollout_amplification'],atol=2e-12)
    def ss(g):return np.array([np.exp(np.interp(g,ANCHORS,v)) for v in ls.T])
    def normal(x):return {**x,'z':x['z']/ss(x['gain'])[:,None]}
    fits=[normal(x) for x in by['fit']];worst=0.;n=0
    for name,v in r['results'].items():
        raw=name.startswith('raw_');m=name[4:] if raw else name
        def make(l):
            f,norm=model(by['fit'] if raw else fits,m,l)
            if raw:return f,norm
            return lambda x,t:f(normal(x),t)*ss(x['gain'])[1:,None],norm
        grid=[]
        for l in LAMBDAS:
            f,_=make(l);grid.append(float(np.mean([np.mean((f(x,True)[:2]-x['z'][1:3])**2) for x in by['val']])))
        np.testing.assert_allclose(grid,v['val_grid'],atol=2e-10,rtol=1e-7)
        assert grid[LAMBDAS.index(v['ridge'])]<=min(grid)+2e-10
        f,norm=make(v['ridge']);np.testing.assert_allclose(norm,v['anchor_operator_norms' if raw else 'normalized_anchor_norms'],atol=1e-8,rtol=1e-7)
        for part in ('gaincal','held'):
            for teacher,t in ((True,'teacher'),(False,'rollout')):
                e=np.stack([np.mean((f(x,teacher)-x['z'][1:])**2,axis=1) for x in by[part]])
                np.testing.assert_allclose(e,v[part][t]['case_mse'],atol=2e-10,rtol=1e-7)
                np.testing.assert_allclose(e.mean(0),v[part][t]['horizon_mse'],atol=2e-10,rtol=1e-7)
                worst=max(worst,float(np.max(abs(e-v[part][t]['case_mse']))));n+=e.size
    def gate(p):
        a=r['results']['candidate'][p]['rollout']
        return all(a['mse']<v[p]['rollout']['mse'] and a['horizon_mse'][2]<v[p]['rollout']['horizon_mse'][2] for m,v in r['results'].items() if m!='candidate')
    assert gate('gaincal')==r['intermediate_gate'] and (gate('gaincal') and gate('held'))==r['held_gate']
    return dict(seed=receipt['seed'],comparisons=n,max_mse_delta=worst,held_gate=r['held_gate'])
def main():
    p=argparse.ArgumentParser();p.add_argument('paths',nargs='+',type=Path);p.add_argument('--receipt',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    saved={r['seed']:r for r in json.loads(a.receipt.read_text())};out=[]
    for path in a.paths:
        d=json.loads(path.read_text());out.append(verify(d,saved[d['capture']['seed']]))
    print(out);a.out.write_text(json.dumps(out,indent=2,sort_keys=True,allow_nan=False)+'\n')
if __name__=='__main__':main()
