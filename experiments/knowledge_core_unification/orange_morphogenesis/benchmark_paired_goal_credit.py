"""M79 source-disjoint same-goal paired voltage teaching vs identical
paired absolute credit. Same actual teacher, same physical branch calls
and update count; actual held native spiking contrast.
"""
from pathlib import Path
import argparse,json
import torch
from .benchmark_hapt_effects import load,HAPT_SHA
from .benchmark_scope_operator import Native,ASSETS
from .benchmark_sensor_branch_credit import run
from .real_goal_sensor_patterns import patterns
if __name__=='__main__':
    c=argparse.ArgumentParser();c.add_argument('--assets',type=Path,required=True);c.add_argument('--out',type=Path,required=True);a=c.parse_args();torch.set_num_threads(1)
    events,users=load(a.assets/'hapt'/'hapt.zip');rows=[]
    for seed,width in ((77101,256),(77111,512),(79101,256),(79111,512)):
        n=Native(a.assets,seed)
        for contrast in (0.,.5):
            r=run(seed,width,'standard',events,users,n,False,amplitude_coded=True,pattern_provider=patterns,extra_arms=('target_only','state_only'),same_goal_pairs=True,pair_credit=contrast);rows.append(r);print(r,flush=True)
    a.out.write_text(json.dumps(dict(scope='same actual independent raw teacher; matched absolute-vs-contrast local two-source voltage credit; same numeric target cue',source='https://doi.org/10.24432/C54G7M',archive_sha=HAPT_SHA,assets=ASSETS,panels=rows),indent=2,sort_keys=True)+'\n')
