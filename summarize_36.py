import json
from pathlib import Path
import numpy as np
from run_causal_memory_36 import MODES
ROOT=Path(__file__).resolve().parent/'results'
def aggregate(runs):
    out={}
    for mode in MODES:
        q=[r['test'][mode] for r in runs];phase=[]
        for i in range(3):phase.append({k:sum(r['phases'][i][k] for r in q) for k in q[0]['phases'][i]})
        events={k:sum(sum(e['event']==k for e in r['events']) for r in q) for k in ('detect','reuse','acquire','defer')}
        ret=[];first=[]
        for run,r in zip(runs,q):
            b=run['bounds'];
            # first completed investigation after boundary (not necessarily correct profile).
            for ix,arr in [(1,first),(2,ret)]:
                done=[e for e in r['events'] if e['event'] in ('reuse','acquire') and b[ix]<=e['episode']<b[ix+1]]
                if done:arr.append(dict(seed=run['seed'],delay=done[0]['episode']-b[ix]+1,event=done[0]['event'],slot=done[0]['slot']))
        out[mode]=dict(phases=phase,total_reward=sum(p['reward'] for p in phase),total_optimal=sum(p['optimal'] for p in phase),probes=sum(r['probes'] for r in q),events=events,initial_preserved=sum(r['initial_preserved']==True for r in q),first_switch=first,return_switch=ret,return_first24_reward=phase[2]['first24_reward'],return_first24_optimal=phase[2]['first24_optimal'])
    return out
if __name__=='__main__':
    c=json.loads((ROOT/'causal_controlled_36.json').read_text());out={'controlled':{k:aggregate(v) for k,v in c.items()},'controlled_ticks':sum(r['ticks'] for v in c.values() for r in v),'controlled_world_calls':sum(96+4*r['bounds'][-1] for v in c.values() for r in v)}
    p=ROOT/'causal_physical_36.json'
    if p.exists():
        r=json.loads(p.read_text());out.update(physical=aggregate(r),physical_ticks=sum(v['physical_ticks'] for v in r),restores=sum(v['restores'] for v in r),physical_train_awake=sum(v['train_awake'] for v in r),physical_train_n=sum(v['train_n'] for v in r),verify=json.loads((ROOT/'verify_36.json').read_text()))
    (ROOT/'summary_36.json').write_text(json.dumps(out,indent=2));
    for k,a in out['controlled'].items():print(k,[(m,v['total_reward'],v['probes'],v['return_first24_reward'],v['events']) for m,v in a.items()]);
    if 'physical' in out:print('physical',[(m,v['total_reward'],v['probes'],v['return_first24_reward'],v['events']) for m,v in out['physical'].items()])
