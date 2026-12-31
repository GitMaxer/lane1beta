"""M48 actual annotated before-posture context guard, same native numeric cue
and learned conditional M. Cross-CAL real physical wrong-prestate negatives,
source receipt derived context not extra independent evidence; coverage tradeoff.
"""
from pathlib import Path
import argparse,json
from .benchmark_hapt_effects import load,HAPT_SHA
from .benchmark_conditional_hapt import run
from .benchmark_scope_operator import Native,ASSETS
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--hapt',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();events,users=load(a.hapt);rows=[]
    for seed,width in ((48101,256),(48111,512),(48121,256)):
        n=Native(a.assets,seed)
        for mode in ('boundary_state','relative_motion'):
            r=run(seed,width,mode,events,users,n,cue_eval=True,state_gate_eval=True);rows.append(r);print(r,flush=True)
        assert n.initial==n.pins()
    a.out.write_text(json.dumps(dict(scope='real HAPT current measured context and external source witness, strict cross-cal negative before-state guard',source='https://doi.org/10.24432/C54G7M',license='CC BY 4.0',archive_sha=HAPT_SHA,assets=ASSETS,panels=rows),indent=2,sort_keys=True)+'\n')
