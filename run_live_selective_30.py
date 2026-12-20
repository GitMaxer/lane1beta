"""Prospective independent seed, no within-arm restores. All arms matched at start."""
from capture_selective_30 import Trial,ROOT,np,json,N,primary,branch
from analyze_selective_30 import train,RecoveryBudget,RecoveryCost
import time
SEED=8803

def run():
    t=Trial(SEED);t.setup();s=t.snapshot();print('live prefix ready',flush=True)
    p=ROOT/'results'/'paired_selective_30.json'
    for _ in range(600):
        if p.exists():
            try:d=json.loads(p.read_text());break
            except json.JSONDecodeError:pass
        time.sleep(1)
    else:raise RuntimeError('missing fit trials')
    m=train(d);cost=RecoveryCost();modes={}
    for mode in ('accept','budgeted','always_first','full'):
        t.restore(s);b=RecoveryBudget();rows=[];start=t.executed
        for k in range(40,40+N):
            y,gap,noise,gap2,xs=t.rows[k];base=primary(t,xs,gap);n=12*len(xs)
            if not base['awake']:action='abstain'
            elif mode=='budgeted':action=str(m.choose([base['features']],[[0,12,12,n]],[True],[b.remaining],allow_full=False)[0])
            elif mode=='always_first':action='first' if b.remaining>=12 and base['release']>=m.min_release else 'accept'
            else:action=mode
            outcome=base if action in ('accept','abstain') else branch(t,action,xs,gap);extra=0 if action in ('accept','abstain') else outcome['ticks']
            if mode in ('budgeted','always_first'):b.charge(extra)
            answered=action!='abstain' and base['awake'] and outcome['awake'];correct=answered and outcome['prediction']==y
            rows.append(dict(id=k,target=y,action=action,base=base,outcome=outcome,answered=bool(answered),correct=bool(correct),extra_ticks=extra,utility=cost.utility(correct,answered,extra,abstain=not answered)))
            print('live',mode,k,action,correct,flush=True)
        modes[mode]=dict(rows=rows,correct=sum(r['correct'] for r in rows),answered=sum(r['answered'] for r in rows),awake=sum(r['base']['awake'] for r in rows),extra_ticks=sum(r['extra_ticks'] for r in rows),executed_ticks=t.executed-start,mean_cost=-sum(r['utility'] for r in rows)/len(rows),choices={k:sum(r['action']==k for r in rows) for k in sorted(set(r['action'] for r in rows))})
    return dict(seed=SEED,prefix=t.prefix,sleep=t.sleep,executed_ticks=t.executed,exact_restores=t.restores,oracle_endpoints=t.oracle_frames,modes=modes)
if __name__=='__main__':(ROOT/'results'/'live_selective_30.json').write_text(json.dumps(run(),indent=2,allow_nan=False))
