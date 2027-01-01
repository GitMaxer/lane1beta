"""M393 continuous source-held geometry with true no-context CAL competitor.
One queried action = one raw HAPT packet; target actions unchanged.
"""
import argparse,json
from pathlib import Path
from hashlib import sha256
import numpy as np
from .hapt_observed_transitions import load,HAPT_SHA
from .conditional_observer_geometry import ACTIONS,MeasuredDelta,ConditionalObserverGeometry
def obs(events,u,a):
    r=events[u,a];b=np.asarray(r['before'],dtype='<f8');z=np.asarray(r['after'],dtype='<f8')
    return MeasuredDelta(r['source'],f'participant:{u}',a,sha256(HAPT_SHA.encode()+b.tobytes()+z.tobytes()).hexdigest(),tuple(map(float,z.mean(0)-b.mean(0))))
def loss(probs,ys):
    t=np.array([p.values for p in ys]);y=np.where(abs(t)>=.05,np.sign(t),0).astype(int)+1;sel=np.take_along_axis(probs,y[...,None],axis=-1)[...,0]
    return float(np.mean(-np.log(np.maximum(sel,1e-12)))),float(np.mean(np.sum((probs-np.eye(3)[y])**2,axis=-1))),int(np.sum(probs.argmax(-1)==y)),int(np.sum((probs.argmax(-1)==y)&(y!=1))),int(np.sum(y!=1))
def run(seed,events,users):
    rng=np.random.default_rng(seed);group=list(map(int,rng.permutation(users)));fit,cal,held=group[:13],group[13:22],group[22:];order=tuple(map(int,rng.permutation(ACTIONS)));query,target=order[:3],order[3:];f=[obs(events,u,a)for u in fit for a in ACTIONS]
    # Joint CAL-only selection: regularization and residual posterior
    # attenuation (lambda=0 is exact no-context competitor).
    grid=(.0,.25,.5,.75,1.);weights=(0.,.25,.5,.75,1.);models={a:ConditionalObserverGeometry(f,shrinkage=a)for a in grid};cal_losses={}
    for shrink,m in models.items():
        accum={w:0. for w in weights}
        for u in cal:
            s=m.start(f'participant:{u}',query,target,expected_model=m.pin());prior=m.predict(s,expected_session=s.pin());y=[obs(events,u,a)for a in target]
            for _ in range(2):
                a=m.choose(s,expected_session=s.pin());s=m.observe(s,obs(events,u,a),expected_session=s.pin(),requested_action=a);posterior=m.predict(s,expected_session=s.pin())
                for w in weights:accum[w]+=loss(prior+w*(posterior-prior),y)[0]
        for w in weights:cal_losses[shrink,w]=accum[w]/(2*len(cal))
    # Prefer smaller update at identical score, then stronger shrinkage.
    shrink,w=min(cal_losses,key=lambda k:(cal_losses[k],k[1],-k[0]));m=models[shrink];metrics={}
    for mode in ('cal-active','cal-random','unregularized-active','no-context'):
        selected=models[0.]if mode=='unregularized-active'else m;weight=1. if mode=='unregularized-active'else 0. if mode=='no-context'else w
        rows={k:dict(nll=0.,brier=0.,correct=0,nonzero_correct=0,nonzero_total=0,targets=0,requests=0)for k in (0,1,2,3)}
        for u in held:
            s=selected.start(f'participant:{u}',query,target,expected_model=selected.pin());prior=selected.predict(s,expected_session=s.pin());random=list(map(int,np.random.default_rng(seed+u).permutation(query)));y=[obs(events,u,a)for a in target]
            for k,r in rows.items():
                if k and weight:
                    a=random[k-1]if mode=='cal-random'else selected.choose(s,expected_session=s.pin());s=selected.observe(s,obs(events,u,a),expected_session=s.pin(),requested_action=a)
                posterior=selected.predict(s,expected_session=s.pin());z=loss(prior+weight*(posterior-prior),y)
                r['nll']+=z[0];r['brier']+=z[1];r['correct']+=z[2];r['nonzero_correct']+=z[3];r['nonzero_total']+=z[4];r['targets']+=18;r['requests']+=len(s.history)
        for r in rows.values():r['nll']/=len(held);r['brier']/=len(held)
        metrics[mode]=rows
    return dict(seed=seed,fit=len(fit),cal=len(cal),held=len(held),query=query,target=target,shrinkage=shrink,context_weight=w,cal_loss=cal_losses[shrink,w],cal_no_context_loss=cal_losses[1.,0.],metrics=metrics)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();events,users=load(a.assets/'hapt'/'hapt.zip');panels=[]
    for seed in list(range(392101,392113))+list(range(393101,393113)):
        r=run(seed,events,users);panels.append(r);print(seed,r['shrinkage'],r['context_weight'],r['metrics']['cal-active'][2],flush=True)
    a.out.write_text(json.dumps(dict(complete=True,scope='real HAPT raw-delta conditional covariance; 12 earlier M392 splits and 12 new panel seeds; nested participant FIT/CAL/HELD; no causal/native claim',source='https://doi.org/10.24432/C54G7M',archive_sha=HAPT_SHA,panels=panels),indent=2,sort_keys=True)+'\n')
