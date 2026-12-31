"""M392 HAPT observer-specific context acquisition; offline replay only.
Fixed query/target action partition per panel and identical target rows across
all modes. Calibration picks noise on independent observers, not HELD.
"""
import argparse,json
from pathlib import Path
from hashlib import sha256
import numpy as np
from .hapt_observed_transitions import load,HAPT_SHA
from .active_observer_context import ACTIONS,MeasuredSigns,ActiveObserverContext
def observation(events,u,a):
    r=events[u,a];b=np.asarray(r['before'],dtype='<f8');z=np.asarray(r['after'],dtype='<f8');d=z.mean(0)-b.mean(0)
    return MeasuredSigns(r['source'],f'participant:{u}',a,sha256(HAPT_SHA.encode()+b.tobytes()+z.tobytes()).hexdigest(),tuple(int(np.sign(x))if abs(x)>=.05 else 0 for x in d))
def get_loss(probs,rows):
    y=np.asarray([r.signs for r in rows])+1;sel=np.take_along_axis(probs,y[...,None],axis=-1)[...,0]
    return np.mean(-np.log(sel)),np.mean(np.sum((probs-np.eye(3)[y])**2,axis=-1)),int(np.sum(probs.argmax(-1)==y)),int(np.sum((probs.argmax(-1)==y)&(y!=1))),int(np.sum(y!=1))
def run(seed,events,users):
    rng=np.random.default_rng(seed);group=list(map(int,rng.permutation(users)));fit,cal,held=group[:13],group[13:22],group[22:];order=tuple(map(int,rng.permutation(ACTIONS)));query,targets=order[:3],order[3:];f=[observation(events,u,a)for u in fit for a in ACTIONS]
    # FIT/CAL choose scalar noise from fixed queries only. Target outcomes
    # never enter query selection; all HELD comparator models identical.
    scores={}
    for noise in (.1,.25,.4,.6):
        m=ActiveObserverContext(f,noise=noise);loss=[]
        for u in cal:
            s=m.start(f'participant:{u}',query,targets,expected_model=m.pin())
            for a in query[:2]:s=m.observe(s,observation(events,u,a),expected_session=s.pin(),requested_action=a)
            loss.append(get_loss(m.predict(s,expected_session=s.pin()),[observation(events,u,a)for a in targets])[0])
        scores[noise]=float(np.mean(loss))
    noise=min(scores,key=scores.get);m=ActiveObserverContext(f,noise=noise)
    metrics={mode:{k:dict(nll=0.,brier=0.,correct=0,nonzero_correct=0,nonzero_total=0,targets=0,requests=0)for k in (0,1,2,3)}for mode in ('active','fixed','query-entropy','random')}
    route_delta=0
    for u in held:
        # Only the query observation is materialized during selection;
        # target source record read separately for evaluation.
        start=m.start(f'participant:{u}',query,targets,expected_model=m.pin())
        initial=m.scores(start,expected_session=start.pin());fixed=sorted(query,key=lambda x:(-initial[x][0],x));random=list(map(int,np.random.default_rng(seed+u).permutation(query)));actual_orders={}
        for mode,rows in metrics.items():
            s=start;used=[]
            for budget in (0,1,2,3):
                if budget:
                    a=m.choose(s,expected_session=s.pin(),mode=mode)if mode in ('active','query-entropy')else (fixed if mode=='fixed'else random)[budget-1]
                    s=m.observe(s,observation(events,u,a),expected_session=s.pin(),requested_action=a);used.append(a)
                z=get_loss(m.predict(s,expected_session=s.pin()),[observation(events,u,a)for a in targets])
                r=rows[budget];r['nll']+=float(z[0]);r['brier']+=float(z[1]);r['correct']+=z[2];r['nonzero_correct']+=z[3];r['nonzero_total']+=z[4];r['targets']+=18;r['requests']+=budget
            actual_orders[mode]=used
        route_delta+=int(actual_orders['active'][:2]!=actual_orders['fixed'][:2])
    for rows in metrics.values():
        for r in rows.values():r['nll']/=len(held);r['brier']/=len(held)
    # Observation requests have no factual execution capability; exact model
    # invalidation refuses former session.
    bad=m.start('new-group',query,targets,expected_model=m.pin());m.withdraw_fit(f[0].source,expected_model=m.pin(),expected_source=f[0].pin())
    try:m.predict(bad,expected_session=bad.pin())
    except ValueError:pass
    else:raise AssertionError
    return dict(seed=seed,fit=len(fit),cal=len(cal),held=len(held),query=query,targets=targets,noise=noise,cal_loss=scores,active_changed_order=route_delta,metrics=metrics,invalidated=1)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();events,users=load(a.assets/'hapt'/'hapt.zip');panels=[]
    for seed in range(392101,392113):
        x=run(seed,events,users);panels.append(x);print(x,flush=True)
    a.out.write_text(json.dumps(dict(complete=True,scope='real HAPT held-person action-context offline replay, target actions fixed and never queried, no execution/native claims',source='https://doi.org/10.24432/C54G7M',archive_sha=HAPT_SHA,panels=panels),indent=2,sort_keys=True)+'\n')
