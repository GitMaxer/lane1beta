"""M53 real HAPT residual calibration on separate physical TRAIN participants.
Global residual gain without label at read; action/group-specific gains
diagnostic only (not autonomous route). All comparators same admitted rows.
"""
from pathlib import Path
import argparse,json
import numpy as np
from .benchmark_hapt_effects import load,HAPT_SHA
from .benchmark_scope_operator import Native,ASSETS
from .real_sensor_patterns import patterns
from .conditional_residual_shrinkage import gain,blend
from .local_dendritic_intervention import unit

def run(seed,width,mode,events,users,n):
    train,held,info=patterns(seed,width,mode,events,users,n);desc={k:v for k,v in info.items() if k not in ('perm','sign','router','owner')};desc.update(seed=seed,width=width,mode=mode,qualified=bool(train and held))
    if not train or not held:return desc
    def arrays(rows):return tuple(np.stack([r[k] for r in rows]) for k in ('flat','bound','teacher'))
    m,p,y=arrays(train);global_gain=gain(m,p,y);r=p-m;mean_weight=float(np.mean(np.sum(r*r,axis=1)/np.maximum(np.sum(y*y,axis=1),1e-12)))
    # Four additional TRAIN equivalent observations as shrinkage prior.
    ridge=4*mean_weight;local={}
    for a in sorted(set(row['activity'] for row in train)):
        aa=[row for row in train if row['activity']==a];local[a]=gain(*arrays(aa),ridge=ridge,prior=global_gain)
    scores={}
    for arm in ('flat','conditional','half','global','local_diagnostic'):
        val=[]
        for row in held:
            l={'flat':0.,'conditional':1.,'half':.5,'global':global_gain,'local_diagnostic':local.get(row['activity'],global_gain)}[arm];z=blend(row['flat'],row['bound'],l);y0=row['teacher'];val.append((float(np.linalg.norm(z-y0)/max(np.linalg.norm(y0),1e-12)),float(unit(z)@unit(y0)),float(abs(np.linalg.norm(z)-np.linalg.norm(y0))/max(np.linalg.norm(y0),1e-12))))
        e,co,mag=np.asarray(val).T;scores[arm]=dict(relative_error=float(e.mean()),relative_mse=float((e*e).mean()),cosine=float(co.mean()),amplitude_error=float(mag.mean()),good_shape=int(sum((e<=.5)&(co>=.75))))
    assert n.initial==n.pins();desc.update(gain=global_gain,local_gains=local,prior_strength=ridge,scores=scores);return desc
if __name__=='__main__':
    c=argparse.ArgumentParser();c.add_argument('--assets',type=Path,required=True);c.add_argument('--out',type=Path,required=True);a=c.parse_args();events,users=load(a.assets/'hapt'/'hapt.zip');rows=[]
    for seed,width in ((49101,256),(49111,512),(51101,256),(51111,512),(53101,256),(53111,512)):
        n=Native(a.assets,seed)
        for mode in ('boundary_state','relative_motion'):
            r=run(seed,width,mode,events,users,n);rows.append(r);print(r,flush=True)
    a.out.write_text(json.dumps(dict(scope='real HAPT conditional residual calibration, independent physical TRAIN/held, not native credit',source='https://doi.org/10.24432/C54G7M',archive_sha=HAPT_SHA,assets=ASSETS,panels=rows),indent=2,sort_keys=True)+'\n')
