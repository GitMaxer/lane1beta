"""Isolated original Ziwago physiology recovery experiment.
Initial ATP/ADO from I-08 endpoints, other state fresh. Not a host continuation,
not full cortical sleep, no fabricated measurements of language or SEM activity.
"""
from pathlib import Path
import json
import numpy as np
import torch
from ziwago.organism.physiology import OrganismPhysiology
ROOT=Path(__file__).resolve().parent

def run(seed):
    with np.load(ROOT/'results'/f'continuous08_{seed}.npz',allow_pickle=False) as z:
        initial=z['zone_state'][-1].astype(float);load=z['zone_state'][-240:,:,2].astype(float).mean(0)
    results={}
    for name,sleep,low_load in [('rest_awake',False,True),('rest_nrem',True,True),('load_awake',False,False),('load_nrem',True,False)]:
        c=OrganismPhysiology(3);c.zone_atp=torch.tensor(initial[:,0],dtype=torch.float64);c.zone_ado=torch.tensor(initial[:,1],dtype=torch.float64);c.s.lactate=float(c.zone_atp.mean())
        if sleep:c.request_sleep()
        drive=torch.tensor(np.zeros(3) if low_load else load,dtype=torch.float64);samples=[]
        for t in range(0,6001,100):
            if t:c.advance(drive,dt_ms=100.)
            a=c.zone_atp.numpy();d=c.zone_ado.numpy();r=a/(1+(d/.35)**2)
            if t in (0,500,1000,2000,3000,4000,6000):samples.append(dict(ms=t,phase=c.phase,atp=float(a.mean()),ado=float(d.mean()),release=float(r.mean())))
        results[name]=dict(samples=samples,transitions=c.phase_events)
    return dict(seed=seed,initial=initial.tolist(),recorded_mean_load=load.tolist(),runs=results)
if __name__=='__main__':
    torch.set_num_threads(1);out={'runs':[run(s) for s in (1237,1423)]};(ROOT/'results'/'recovery_09.json').write_text(json.dumps(out,indent=2,allow_nan=False));
    for r in out['runs']:
        print(r['seed'],[(k,v['samples'][-1]) for k,v in r['runs'].items()])
