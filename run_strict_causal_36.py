"""Post-main-analysis fresh-seed guard test; fixed per-attempt alpha .05.
No claim of familywise error control across repeated adaptive probes.
"""
import json
from pathlib import Path
import numpy as np
from run_causal_memory_36 import World,Policy,report
from ziwago.scco.causal_memory import Profile,ContextMemory
from ziwago.scco.action_genesis import Trace
ROOT=Path(__file__).resolve().parent

def run(seed,kind):
    rng=np.random.default_rng(seed);n0=96;bounds=[0,80,200,320];n=320;states=rng.integers(2,size=n0+n);u=rng.random(n0+n);reg=np.zeros(n0+n,int)
    if kind!='stable':reg[n0+80:n0+200]=1
    tr=Trace(4);proxy=[];ticks=0
    for k in states:
        k=int(k)^int(rng.random()<.1);gap=int(rng.choice([2,10,20,36,60]));x=np.zeros((gap+4,4),np.uint8);x[0,k]=1;x[gap,1-k]=1;x[-1,2]=1
        for row in x:tr.step(tr.next_tick,row,np.ones(4))
        proxy.append(int(tr.order([(0,1)])[0]<0));ticks+=len(x)
    w=World(states[:n0],u[:n0],reg[:n0]);cal=[]
    for i,x in enumerate(proxy[:n0]):
        a=int(rng.integers(2));o=w.act(i,a,i*2+1);cal.append((x,a,o.reward))
    initial=Profile.fit(cal);out={}
    for mode in ('memory','guarded'):
        p=Policy('memory',initial,cal,seed+21)
        if mode=='guarded':p.memory=ContextMemory(initial,seed+21,alpha=.05)
        w=World(states[n0:],u[n0:],reg[n0:],kind);rows=[]
        for i,x in enumerate(proxy[n0:]):
            a=p.choose(i,i*2,x);o=w.act(i,a,i*2+1);p.resolve(x,o);rows.append(dict(proxy=x,action=a,reward=o.reward,optimal=int(a==w.optimal(i)),awake=1))
        out[mode]=report(rows,bounds,p,kind)
    return dict(seed=seed,kind=kind,ticks=ticks,bounds=bounds,test=out)
if __name__=='__main__':
    out={k:[run(s,k) for s in range(36101,36121)] for k in ('reverse','stable','null')}
    (ROOT/'results'/'strict_causal_36.json').write_text(json.dumps(out,indent=2,allow_nan=False))
    for k,rs in out.items():
        for m in ('memory','guarded'):
            q=[r['test'][m] for r in rs];print(k,m,'reward',sum(sum(p['reward'] for p in r['phases']) for r in q),'probes',sum(r['probes'] for r in q),'null acquisitions B',sum(sum(e['event']=='acquire' and 80<=e['episode']<200 for e in r['events']) for r in q),'acq',sum(sum(e['event']=='acquire' for e in r['events']) for r in q),'defer',sum(sum(e['event']=='defer' for e in r['events']) for r in q))
