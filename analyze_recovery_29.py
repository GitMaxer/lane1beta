"""Frozen policy evaluation on held physical branch opportunities (not a live rollout)."""
import json
from pathlib import Path
import numpy as np
from ziwago.scco.functional_recovery import RecoveryCost,fit_policy,ACTIONS
ROOT=Path(__file__).resolve().parent


def observations(r):return [r['base'],r['branches']['repeat'],r['branches']['wait_repeat']]
def matrices(rows):
    x=np.array([r['base']['evidence'] for r in rows]);c=np.array([[v['prediction']==r['target'] for v in observations(r)] for r in rows]);a=np.array([[v['awake'] and r['base']['awake'] for v in observations(r)] for r in rows]);t=np.array([[0,r['branches']['repeat']['ticks'],r['branches']['wait_repeat']['ticks']] for r in rows]);return x,c,a,t

def evaluate_action(r,action,cost):
    base=r['base'];v=base if action in ('accept','abstain') else r['branches'][action];ticks=0 if action in ('accept','abstain') else v['ticks'];assert ticks<=cost.max_ticks
    answered=action!='abstain' and base['awake'] and v['awake'];correct=answered and v['prediction']==r['target'];base_correct=base['awake'] and base['prediction']==r['target'];
    return dict(action=str(action),answered=bool(answered),correct=bool(correct),error=bool(answered and not correct),rescued=bool(correct and not base_correct),lost=bool(base_correct and not correct),wrong_to_right=bool(correct and base['awake'] and not base_correct),right_to_wrong=bool(answered and not correct and base_correct),ticks=ticks,utility=cost.utility(correct,answered,ticks,abstain=not answered),load_integral=0. if ticks==0 else v['load_integral'])

def stats(rows,choices,cost,details=False):
    d=[evaluate_action(r,k,cost) for r,k in zip(rows,choices)];n=len(d);s={k:sum(v[k] for v in d) for k in ('answered','correct','error','rescued','lost','wrong_to_right','right_to_wrong','ticks','utility','load_integral')};s.update(n=n,abstained=n-s['answered'],coverage=s['answered']/n,accuracy=s['correct']/s['answered'] if s['answered'] else None,correct_per_opportunity=s['correct']/n,mean_utility=s['utility']/n,choices={k:int(sum(v['action']==k for v in d)) for k in sorted(set(choices))});
    if details:s['decisions']=d
    return s

def compare(rows,cost,model,chem_threshold,conf_threshold):
    x,c,a,t=matrices(rows);n=len(rows);chosen=model.choose(x,t,a[:,0]);
    # Fixed policies: all actionable decisions based on the primary observation only.
    ctl={'accept':np.full(n,'accept'),'repeat':np.full(n,'repeat'),'wait_repeat':np.full(n,'wait_repeat'),'quiet':np.full(n,'quiet'),'wait_quiet':np.full(n,'wait_quiet'),'abstain':np.full(n,'abstain'),'chem_gate':np.where(x[:,1]>=chem_threshold,'accept','abstain'),'confidence_gate':np.where(x[:,0]>=conf_threshold,'accept','abstain'),'chem_retry':np.where(x[:,1]>=chem_threshold,'accept','repeat'),'policy':chosen}
    ctl={k:np.where(a[:,0],v,'abstain') for k,v in ctl.items()}
    # Hindsight is an upper bound only, not a deployable policy.
    ctl['oracle']=np.array([max(ACTIONS,key=lambda k:evaluate_action(r,k,cost)['utility']) for r in rows])
    return {k:stats(rows,v,cost,details=k=='policy') for k,v in ctl.items()}

def controlled():
    rng=np.random.default_rng(8701);x=rng.uniform(.1,.9,(240,5));regime=x[:,1]<.5;c=np.column_stack([~regime,regime,regime]);a=np.ones_like(c);t=np.tile([0,48,72],(240,1));cost=RecoveryCost();m=fit_policy(x[:120],c[:120],a[:120],cost=cost);p=m.choose(x[120:],t[120:],a[120:,0]);i=np.array([ACTIONS.index(k) for k in p]);chosen=np.where(i==3,False,c[120:][np.arange(120),np.minimum(i,2)]);u=[cost.utility(bool(ok),True,int(t[120+j,min(k,2)]) if k!=3 else 0,abstain=k==3) for j,(ok,k) in enumerate(zip(chosen,i))];return dict(n=120,base_correct=int(c[120:,0].sum()),policy_correct=int(chosen.sum()),choices={k:int((p==k).sum()) for k in ACTIONS},mean_utility=float(np.mean(u)),base_mean_utility=float(-np.mean(~c[120:,0])))

def run():
    source=json.loads((ROOT/'results'/'paired_recovery_29.json').read_text());train=[];test=[]
    for r in source['runs']:
        dest=train if r['seed'] in source['fit_seeds'] else test
        for row in r['rows']:dest.append(dict(row,seed=r['seed']))
    # Historical I-28 thresholds, not refitted to these outcomes.
    hist=json.loads((ROOT/'results'/'availability_28.json').read_text())['physical']['methods'];ct=hist['chemistry']['threshold'];ft=hist['confidence']['threshold'];x,c,a,t=matrices(train)
    results={}
    for tick in (0.,.002,.005):
        cost=RecoveryCost(tick=tick);model=fit_policy(x,c,a,cost=cost)
        results[str(tick)]=dict(cost=vars(cost),test=compare(test,cost,model,ct,ft),train=compare(train,cost,model,ct,ft),by_seed={str(seed):compare([r for r in test if r['seed']==seed],cost,model,ct,ft) for seed in source['test_seeds']},parameters=dict(mean=model.mean.tolist(),scale=model.scale.tolist(),weights=model.weights.tolist()))
    contrasts={}
    for first,second in [('repeat','quiet'),('wait_repeat','wait_quiet'),('wait_repeat','repeat')]:
        av=[r['branches'][first] for r in test];bv=[r['branches'][second] for r in test]
        ac=np.array([v['awake'] and r['base']['awake'] and v['prediction']==r['target'] for r,v in zip(test,av)]);bc=np.array([v['awake'] and r['base']['awake'] and v['prediction']==r['target'] for r,v in zip(test,bv)])
        contrasts[first+'_vs_'+second]=dict(first_correct=int(ac.sum()),second_correct=int(bc.sum()),first_only=int((ac&~bc).sum()),second_only=int((bc&~ac).sum()),first_awake=sum(v['awake'] for v in av),second_awake=sum(v['awake'] for v in bv),first_mean_release=float(np.mean([v['release'] for v in av])),second_mean_release=float(np.mean([v['release'] for v in bv])),first_mean_load=float(np.mean([v['mean_load'] for v in av])),second_mean_load=float(np.mean([v['mean_load'] for v in bv])),first_ticks=sum(v['ticks'] for v in av),second_ticks=sum(v['ticks'] for v in bv))
    return dict(fit_seeds=source['fit_seeds'],test_seeds=source['test_seeds'],fit_n=len(train),test_n=len(test),fit_awake=int(a[:,0].sum()),test_awake=sum(r['base']['awake'] for r in test),thresholds=dict(chemistry=ct,confidence=ft),controlled=controlled(),paired_contrasts=contrasts,results=results)
if __name__=='__main__':
    import sys
    d=run();path=ROOT/'results'/'recovery_policy_29.json'
    if '--verify' in sys.argv:assert json.loads(json.dumps(d,allow_nan=False))==json.loads(path.read_text());print('exact repeat')
    else:path.write_text(json.dumps(d,indent=2,allow_nan=False))
    print('controlled',d['controlled']);print('fit/test awake',d['fit_awake'],d['test_awake']);
    for k,r in d['results']['0.002']['test'].items():print(k,{x:r[x] for x in ('correct','error','abstained','wrong_to_right','right_to_wrong','ticks','mean_utility','choices')})
