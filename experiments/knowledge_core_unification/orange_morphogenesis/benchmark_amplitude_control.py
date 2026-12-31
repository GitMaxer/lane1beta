"""M54 same actual amplitude-coded teacher for all arms. Constant amplitude
from physical TRAIN predicted gains; shuffled predicted gains preserve
exact capped distribution within TRAIN and HELD without any raw target.
No measured device energy claim; same teacher, prefix, local update budget.
"""
from pathlib import Path
import argparse,json
import torch
from .benchmark_hapt_effects import load,HAPT_SHA
from .benchmark_scope_operator import Native,ASSETS
from .benchmark_sensor_branch_credit import run
if __name__=='__main__':
    c=argparse.ArgumentParser();c.add_argument('--assets',type=Path,required=True);c.add_argument('--out',type=Path,required=True);a=c.parse_args();torch.set_num_threads(1)
    events,users=load(a.assets/'hapt'/'hapt.zip');rows=[]
    for seed,width in ((49101,256),(49111,512),(54101,256),(54111,512)):
        n=Native(a.assets,seed)
        for mode in ('boundary_state','relative_motion'):
            r=run(seed,width,mode,events,users,n,False,amplitude_coded=True,amplitude_controls=True);rows.append(r);print(r,flush=True)
    a.out.write_text(json.dumps(dict(scope='same actual amplitude-coded teacher, predicted amplitude dynamic vs TRAIN constant vs DIN matched shuffled gain',source='https://doi.org/10.24432/C54G7M',archive_sha=HAPT_SHA,assets=ASSETS,panels=rows),indent=2,sort_keys=True)+'\n')
