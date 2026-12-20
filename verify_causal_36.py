"""Independent timestamp/receipt audit and deterministic policy replay."""
import json
from pathlib import Path
import numpy as np
from run_causal_memory_36 import Policy,MODES,World
from ziwago.scco.causal_memory import Profile
from ziwago.scco.action_genesis import ValueHead,ActionOutcome
ROOT=Path(__file__).resolve().parent

def verify():
    p=ROOT/'results';runs=json.loads((p/'causal_physical_36.json').read_text());count=0;receipts=0;predictions=0;phasechecks=0
    def check(a,last):
        nonlocal count,phasechecks
        s=a['spikes'].reshape(len(a['ticks']),-1).astype(bool);t=a['ticks'];assert np.all(np.diff(t)==1);rec=a['records'];assert len(rec)==len(a['features']);ends={int(e)-1:i for i,(_,e) in enumerate(rec)}
        for k,row in enumerate(s):
            last[row]=t[k]
            if k in ends:
                i=ends[k];age=t[k]-last;valid=(last>=0)&(age<96);f=np.concatenate([valid&(age>=l)&(age<h) for l,h in [(0,12),(12,36),(36,96)]]);assert np.array_equal(f,a['features'][i]);count+=1
        return last
    for run in runs:
        seed=run['seed'];train=np.load(p/f'causal36_{seed}_train.npz');last=check(train,np.full(192,-1,np.int64));head=ValueHead(train['features'][:64],train['actions'][:64],train['rewards'][:64]);assert np.array_equal(head.action(train['features'][64:]),train['proxy']);cal=[(int(x),int(a),int(y)) for x,a,y in zip(train['proxy'],train['actions'][64:],train['rewards'][64:])];initial=Profile.fit(cal);assert np.allclose(initial.means,run['initial']);assert np.array_equal(train['rewards'],train['uniforms']<np.where(train['actions']==train['states'],.9,.1));receipts+=len(train['actions'])
        assert np.array_equal(train['awake'],[int(np.all(train['phase'][b:e]==0)) for b,e in train['records']]);phasechecks+=len(train['awake'])
        for mode in MODES:
            a=np.load(p/f'causal36_{seed}_{mode}.npz');assert a['ticks'][0]==train['ticks'][-1]+1;check(a,last.copy());rows=run['test'][mode]['rows'];policy=Policy(mode,initial,cal,seed+21);xs=head.action(a['features']);w=World(a['states'],a['uniforms'],a['regimes']);
            for i,(r,x) in enumerate(zip(rows,xs)):
                b,e=a['records'][i];tick=int(a['ticks'][e-1]);act=policy.choose(i,tick,int(x));assert act==r['action'] and x==r['proxy'];o=w.act(i,act,tick+1);assert o.reward==r['reward'] and int(act==w.optimal(i))==r['optimal'];policy.resolve(int(x),o);assert r['awake']==int(np.all(a['phase'][b:e]==0));phasechecks+=1;predictions+=1;receipts+=1
            for key,v in policy.summary().items():assert json.loads(json.dumps(v))==run['test'][mode][key]
    return dict(feature_rows=count,receipts=receipts,policy_actions=predictions,phase_checks=phasechecks)
if __name__=='__main__':
    r=verify();(ROOT/'results'/'verify_36.json').write_text(json.dumps(r,indent=2));print(r)
