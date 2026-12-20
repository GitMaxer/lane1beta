"""One independent prospective continuous trajectory per arm, matched prefix.
No runtime rollback within an arm; only between whole experimental arms.
"""
from capture_recovery_29 import Trial,ROOT,np,json,PAUSE,N
from analyze_recovery_29 import matrices
from ziwago.scco.functional_recovery import RecoveryCost,fit_policy
import time
SEED=8303

def run():
    t=Trial(SEED);t.setup();origin=t.snapshot();print('live prefix ready',t.prefix,flush=True)
    path=ROOT/'results'/'paired_recovery_29.json'
    # The driver is launched concurrently with the independent training trials.
    # For ordinary reproduction the file already exists.
    for _ in range(1200):
        if path.exists():
            try:d=json.loads(path.read_text());break
            except json.JSONDecodeError:pass
        time.sleep(1)
    else:raise RuntimeError('paired training missing')
    rows=[row for r in d['runs'] if r['seed'] in d['fit_seeds'] for row in r['rows']];x,c,a,durations=matrices(rows);cost=RecoveryCost();policy=fit_policy(x,c,a,cost=cost)
    results={}
    for mode in ('accept','policy','repeat'):
        t.restore(origin);start=t.executed;rr=[]
        for k in range(40,40+N):
            # Target is deliberately unused until after the action is complete.
            y,gap,noise,gap2,xs=t.rows[k];base=t.evaluate(t.advance(xs));n=len(xs)*12
            if not base['awake']:action='abstain'
            elif mode=='policy':action=str(policy.choose([base['evidence']],[[0,n,n+PAUSE]],[base['awake']])[0])
            else:action=mode
            outcome=base if action in ('accept','abstain') else t.evaluate(t.branch(action,xs));extra=0 if action in ('accept','abstain') else outcome['ticks']
            answered=action!='abstain' and base['awake'] and outcome['awake'];correct=answered and outcome['prediction']==y
            rr.append(dict(id=k,target=y,action=action,base=base,outcome=outcome,answered=bool(answered),correct=bool(correct),extra_ticks=extra,utility=cost.utility(correct,answered,extra,abstain=not answered)))
            print('live',mode,k,action,correct,flush=True)
        n=len(rr);results[mode]=dict(rows=rr,executed_ticks=t.executed-start,extra_ticks=sum(r['extra_ticks'] for r in rr),correct=sum(r['correct'] for r in rr),answered=sum(r['answered'] for r in rr),base_awake=sum(r['base']['awake'] for r in rr),mean_utility=sum(r['utility'] for r in rr)/n,choices={k:sum(r['action']==k for r in rr) for k in sorted(set(r['action'] for r in rr))})
    return dict(seed=SEED,prefix_ticks=t.prefix,sleep_ticks=t.sleep,executed_ticks=t.executed,exact_restores=t.restores,oracle_endpoints=t.oracle_frames,cost=vars(cost),modes=results)
if __name__=='__main__':
    path=ROOT/'results'/'live_recovery_29.json';path.write_text(json.dumps(run(),indent=2,allow_nan=False))
