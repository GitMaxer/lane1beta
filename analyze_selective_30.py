"""Frozen held comparisons; never fit on held targets."""
from pathlib import Path
import json
import numpy as np
from ziwago.scco.selective_recovery import ACTIONS,fit_policy,RecoveryBudget
from ziwago.scco.functional_recovery import RecoveryCost
ROOT=Path(__file__).resolve().parent

def observations(r):return [r['base']]+[r['branches'][a] for a in ACTIONS[1:4]]
def matrices(rows):
    return (np.array([r['base']['features'] for r in rows]),np.array([[v['prediction']==r['target'] for v in observations(r)] for r in rows]),np.array([[v['awake'] and r['base']['awake'] for v in observations(r)] for r in rows]),np.array([[0,12,12,r['branches']['full']['ticks']] for r in rows]))
def train(d,cost=RecoveryCost()):
    rows=[r for run in d['runs'] if run['seed'] in d['fit_seeds'] for r in run['rows']];x,c,a,t=matrices(rows);return fit_policy(x,c,a,cost=cost)
def decision(row,action,cost):
    b=row['base'];v=b if action in ('accept','abstain') else row['branches'][action];ticks=0 if action in ('accept','abstain') else v['ticks'];answered=action!='abstain' and b['awake'] and v['awake'];correct=answered and v['prediction']==row['target'];orig=b['awake'] and b['prediction']==row['target']
    return dict(action=str(action),correct=bool(correct),answered=bool(answered),error=bool(answered and not correct),repaired=bool(correct and not orig),spoiled=bool(answered and not correct and orig),lost=bool(orig and not correct),ticks=ticks,utility=cost.utility(correct,answered,ticks,abstain=not answered),load=0. if ticks==0 else v['load_integral'],release=v['release'])
def summary(rows,actions,cost):
    ds=[decision(r,a,cost) for r,a in zip(rows,actions)];n=len(ds);z={k:sum(d[k] for d in ds) for k in ('correct','answered','error','repaired','spoiled','lost','ticks','utility','load')};z.update(n=n,abstained=n-z['answered'],mean_cost=-z['utility']/n,mean_release=float(np.mean([d['release'] for d in ds])),choices={a:sum(d['action']==a for d in ds) for a in sorted(set(actions))},decisions=ds);return z

def compare(rows,m):
    x,c,a,t=matrices(rows);n=len(rows);rng=np.random.default_rng(3025);modes={k:np.full(n,k) for k in ('accept','first','second','quiet','full','abstain')};modes['random_segment']=rng.choice(['first','second'],n);modes['lower_density']=np.where(x[:,5]<=x[:,6],'first','second');modes['policy']=m.choose(x,t,a[:,0],np.full(n,120));modes['selective_only']=m.choose(x,t,a[:,0],np.full(n,120),allow_full=False)
    b=RecoveryBudget();actions=[]
    for i in range(n):
        action=m.choose(x[i:i+1],t[i:i+1],a[i:i+1,0],[b.remaining],allow_full=False)[0];b.charge(int(t[i,ACTIONS.index(action)]) if action!='abstain' else 0);actions.append(action)
    modes['budgeted']=actions
    modes['oracle']=[max(ACTIONS,key=lambda k:decision(r,k,m.cost)['utility']) for r in rows]
    return {k:summary(rows,np.where(a[:,0],v,'abstain'),m.cost) for k,v in modes.items()}
def controlled():
    rng=np.random.default_rng(3031);x=rng.uniform(.25,.85,(240,7));regime=x[:,5]<x[:,6];c=np.c_[np.zeros(240,dtype=bool),regime,~regime,np.ones(240,dtype=bool)];a=np.ones_like(c);m=fit_policy(x[:120],c[:120],a[:120]);p=m.choose(x[120:],np.tile([0,12,12,72],(120,1)),a[120:,0],np.full(120,120));i=np.array([ACTIONS.index(k) for k in p]);correct=(i!=4)&c[120:][np.arange(120),np.minimum(i,3)];ticks=np.array([0,12,12,72,0])[i];return dict(n=120,correct=int(correct.sum()),ticks=int(ticks.sum()),full_ticks=8640,choices={k:int((p==k).sum()) for k in ACTIONS},mean_cost=float(np.mean([ -m.cost.utility(bool(v),True,int(t),abstain=k==4) for v,t,k in zip(correct,ticks,i)])))
def run():
    d=json.loads((ROOT/'results'/'paired_selective_30.json').read_text());runs=[r for r in d['runs'] if r['seed'] in d['test_seeds']];out={}
    for price in (.002,0.):
        m=train(d,RecoveryCost(tick=price));by={str(r['seed']):compare(r['rows'],m) for r in runs};keys=next(iter(by.values()));agg={}
        for k in keys:
            vals=[v[k] for v in by.values()];z={j:sum(v[j] for v in vals) for j in ('n','correct','answered','error','repaired','spoiled','lost','ticks','utility','load','abstained')};z['mean_cost']=-z['utility']/z['n'];agg[k]=z
        out[str(price)]=dict(by_seed=by,aggregate=agg,parameters=dict(mean=m.mean.tolist(),scale=m.scale.tolist(),weights=m.weights.tolist()))
    return dict(fit_seeds=d['fit_seeds'],test_seeds=d['test_seeds'],controlled=controlled(),results=out)
if __name__=='__main__':
    import sys
    d=run();p=ROOT/'results'/'selective_policy_30.json'
    if '--verify' in sys.argv:assert json.loads(json.dumps(d,allow_nan=False))==json.loads(p.read_text());print('exact repeat')
    else:p.write_text(json.dumps(d,indent=2,allow_nan=False))
    print(d['controlled']);print(json.dumps(d['results']['0.002']['aggregate'],indent=2))
