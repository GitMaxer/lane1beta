"""M44 actual numeric native BPE cue + real measured before-state to local
conditional HAPT chart; subject disjoint held sensor observations. Authored
annotation phrases, controlled lexical context, not natural speech.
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
                r=run(seed,width,mode,events,users,n,cue_eval=True);rows.append(r);print(r,flush=True)
        assert n.initial==n.pins()
    a.out.write_text(json.dumps(dict(scope='actual native 64D BPE cue + actual HAPT observed before-state conditional effect, participant-disjoint source roles',source='https://doi.org/10.24432/C54G7M',license='CC BY 4.0',archive_sha=HAPT_SHA,assets=ASSETS,panels=rows),indent=2,sort_keys=True)+'\n')
