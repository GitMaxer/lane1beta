"""Held seed analysis, fixed head and cost; no held outcomes used by policy."""
from pathlib import Path
import json
import numpy as np
from ziwago.scco.context_recovery import OriginTrace
from ziwago.scco.state_retention import RecencyBank
from ziwago.scco.selective_recovery import fit_policy,RecoveryBudget
from ziwago.scco.functional_recovery import RecoveryCost
ROOT=Path(__file__).resolve().parent


def controlled():
    # First cue lost by an artificial observation mask. Both classes contain A,B,C.
    # The repeat supplies the exact deleted event, an optimistic control, not inferred biology.
    rng=np.random.default_rng(311);out=[]
    for _ in range(120):
        y=int(rng.integers(2));gap=int(rng.choice([24,36,48]));n=gap+24
        x=np.zeros((n,3),np.uint8);x[3,y]=1;x[gap+3,1-y]=1;x[-1,2]=1
        p=np.full(3,-1,np.int64);full=OriginTrace.seal(0,0,x,p,((0,12),(gap,gap+12)))
        q=x[:12].copy();lost=x.copy();lost[:12]=0;t=OriginTrace.seal(0,0,lost,p,full.segments)
        r=t.recover(0,0,n,q);wrong=t.recover(0,1,n,q)
        b=RecencyBank(3,bands=(12,36,96));
        for k,f in enumerate(np.r_[lost,q]):a=b.step(k,f)
        # Fixed, known order rule from age bands. Unknown/missing or tied -> abstain.
        def answer(z):
            v=[np.where(z[:,j])[0] for j in (0,1)]
            if any(not len(u) for u in v) or v[0][0]==v[1][0]:return -1
            return int(v[1][0]>v[0][0])
        out.append(dict(y=y,original=answer(full.original()),missing=answer(t.original()),append=answer(a),origin=answer(r.age),wrong=answer(wrong.age),exact=bool(np.array_equal(r.age,full.original()))))
    return dict(n=len(out),correct={k:sum(r[k]==r['y'] for r in out) for k in ('original','missing','append','origin','wrong')},abstained={k:sum(r[k]==-1 for r in out) for k in ('original','missing','append','origin','wrong')},exact=sum(r['exact'] for r in out),rows=out)


def get(r,a):
    if a in ('accept','abstain'):return r['base']
    if a=='quiet':return r['quiet']
    kind,slot=a.split('_');return r['branches'][slot][kind]


def summary(rows,actions,cost):
    ds=[]
    for r,a in zip(rows,actions):
        v=get(r,a);ticks=0 if a in ('accept','abstain') else v['ticks'];answered=a!='abstain' and v['awake'] and r['base']['awake'];correct=answered and v['prediction']==r['target'];orig=r['base']['awake'] and r['base']['prediction']==r['target']
        ds.append(dict(action=a,correct=bool(correct),answered=bool(answered),repaired=bool(correct and not orig),spoiled=bool(answered and not correct and orig),ticks=ticks,loss=-float(np.log(max(1e-12,v['probabilities'][r['target']]))),utility=cost.utility(correct,answered,ticks,abstain=not answered)))
    z={k:sum(d[k] for d in ds) for k in ('correct','answered','repaired','spoiled','ticks')};z.update(n=len(ds),errors=z['answered']-z['correct'],abstained=len(ds)-z['answered'],mean_cost=-float(np.mean([d['utility'] for d in ds])),nll=float(np.mean([d['loss'] for d in ds if d['answered']])) if z['answered'] else None,choices={k:actions.count(k) for k in sorted(set(actions))},rows=ds);return z


def fit(rows,kind,cost):
    # Four-action inherited model, last action disabled; duplicate accept as unused placeholder.
    x=np.array([r['base']['features'] for r in rows]);v=[[get(r,a) for a in ('accept',kind+'_0',kind+'_1','accept')] for r in rows]
    return fit_policy(x,[[o['prediction']==r['target'] for o in z] for r,z in zip(rows,v)],[[o['awake'] and r['base']['awake'] for o in z] for r,z in zip(rows,v)],cost=cost)


def choose(m,rows,kind):
    b=RecoveryBudget();actions=[]
    for r in rows:
        a=str(m.choose([r['base']['features']],[[0,12,12,12]],[r['base']['awake']],[b.remaining],allow_full=False)[0]);a={'first':kind+'_0','second':kind+'_1'}.get(a,a);b.charge(0 if a in ('accept','abstain') else 12);actions.append(a)
    return actions


def run():
    d=json.loads((ROOT/'results'/'paired_context_31.json').read_text());fitrows=[r for s in d['runs'] if s['seed'] in d['fit_seeds'] for r in s['rows']];held=[s for s in d['runs'] if s['seed'] in d['test_seeds']];rows=[r for s in held for r in s['rows']];cost=RecoveryCost();modes=['accept','quiet']+[f'{k}_{s}' for k in ('physical','origin','wrong','replace') for s in (0,1)];out={k:summary(rows,[k]*len(rows),cost) for k in modes}
    for kind in ('origin','physical'):
        m=fit(fitrows,kind,cost);a=[a for s in held for a in choose(m,s['rows'],kind)];out[kind+'_policy']=summary(rows,a,cost)
    diagnostic={k:dict(mean_added=float(np.mean([get(r,k)['added_events'] for r in rows])),mean_changed=float(np.mean([get(r,k)['changed_features'] for r in rows])),unchanged=sum(get(r,k)['changed_features']==0 for r in rows)) for k in modes if k.startswith(('origin','replace','wrong'))}
    return dict(controlled=controlled(),fit_seeds=d['fit_seeds'],test_seeds=d['test_seeds'],aggregate=out,by_seed={str(s['seed']):{k:summary(s['rows'],[k]*len(s['rows']),cost) for k in modes} for s in held},diagnostic=diagnostic)
if __name__=='__main__':
    import sys
    d=run();p=ROOT/'results'/'context_policy_31.json'
    if '--verify' in sys.argv:assert json.loads(json.dumps(d,allow_nan=False))==json.loads(p.read_text());print('exact repeat')
    else:p.write_text(json.dumps(d,indent=2,allow_nan=False))
    print(d['controlled']['correct']);print({k:{a:v[a] for a in ('correct','repaired','spoiled','ticks','mean_cost','nll')} for k,v in d['aggregate'].items()})
