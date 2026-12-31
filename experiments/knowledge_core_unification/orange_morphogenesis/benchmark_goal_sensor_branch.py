"""M77 actual physical measured teacher, same 64D goal cue for distinct
current states, real native local afferent/spike/mesh trajectory controls.
Source candidate only; native Mesh sees real somatic spikes, no direct read
or manipulation to generate an answer.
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
    for seed,width in ((77101,256),(77111,512),(77121,256),(77131,512)):
        n=Native(a.assets,seed)
        for mode in ('standard','strict'):
            r=run(seed,width,mode,events,users,n,False,amplitude_coded=True,pattern_provider=patterns,extra_arms=('target_only','state_only'),same_goal_pairs=True);rows.append(r);print(r,flush=True)
    a.out.write_text(json.dumps(dict(scope='same numeric64D goal different measured before, chart physical teacher actual native isolated branch effects, held same-person same-goal contrasts',source='https://doi.org/10.24432/C54G7M',archive_sha=HAPT_SHA,assets=ASSETS,panels=rows),indent=2,sort_keys=True)+'\n')
