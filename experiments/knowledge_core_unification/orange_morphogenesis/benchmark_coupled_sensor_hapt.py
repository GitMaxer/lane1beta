"""M52 actual HAPT: conditional effect chart and independent physical
state from same measured pre-frame, strict source coupled; same queries
for previous state guard and new coupled guard.
"""
from pathlib import Path
import argparse,json
from .benchmark_hapt_effects import load,HAPT_SHA
from .benchmark_conditional_hapt import run
from .benchmark_scope_operator import Native,ASSETS
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--hapt',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();events,users=load(a.hapt);rows=[]
    for seed,width in ((52101,256),(52111,512),(52121,256)):
        n=Native(a.assets,seed)
        for mode in ('boundary_state','relative_motion'):
            r=run(seed,width,mode,events,users,n,cue_eval=True,witnessed_mode=True,state_gate_eval=True,coupled_gate_eval=True);rows.append(r);print(r,flush=True)
        assert n.initial==n.pins()
    a.out.write_text(json.dumps(dict(scope='actual HAPT physically coupled measured context and effect projection, witnessed typed chart, identical cross queries',source='https://doi.org/10.24432/C54G7M',archive_sha=HAPT_SHA,assets=ASSETS,panels=rows),indent=2,sort_keys=True)+'\n')
