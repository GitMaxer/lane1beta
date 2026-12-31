"""M47 declared observed HAPT action source witness vs geometry-only binding.
Matched M44 source splits and real sensor rows; explicitly stronger source
identity input, not a pure numeric improvement or autonomous alias learning.
"""
from pathlib import Path
import argparse,json
from .benchmark_hapt_effects import load,HAPT_SHA
from .benchmark_conditional_hapt import run
from .benchmark_scope_operator import Native,ASSETS
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--hapt',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();events,users=load(a.hapt);rows=[]
    for seed in (44101,44109,44121):
        n=Native(a.assets,seed)
        for width in (256,512):
            for mode in ('boundary_state','raw_motion','relative_motion'):
                r=run(seed,width,mode,events,users,n,cue_eval=True,witnessed_mode=True);rows.append(r);print(r,flush=True)
        assert n.initial==n.pins()
    a.out.write_text(json.dumps(dict(scope='real HAPT externally witnessed type + actual native BPE cue and conditional before-state; matched M44 sources',source='https://doi.org/10.24432/C54G7M',license='CC BY 4.0',archive_sha=HAPT_SHA,assets=ASSETS,panels=rows),indent=2,sort_keys=True)+'\n')
