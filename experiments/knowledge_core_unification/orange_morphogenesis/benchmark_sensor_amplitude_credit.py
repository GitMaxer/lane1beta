"""M51 paired amplitude-aware local credit: fixed 64D prefix and maximum
rich afferent norm, scale from physical TRAIN teacher exposure only.
Norm varies with real effect; same seed/splits/teacher and source arms.
Mean input squared differs; this is not equal energy or hardware measurement.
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
    for seed,width in ((49101,256),(49111,512),(51101,256),(51111,512)):
        n=Native(a.assets,seed)
        for mode in ('boundary_state','relative_motion'):
            for amplitude in ((True,) if seed<50000 else (False,True)):
                r=run(seed,width,mode,events,users,n,False,amplitude_coded=amplitude);rows.append(r);print(r,flush=True)
    a.out.write_text(json.dumps(dict(scope='same real HAPT source and physical credit, normalized vs bounded TRAIN-scale amplitude encoding; no equal energy claim',source='https://doi.org/10.24432/C54G7M',archive_sha=HAPT_SHA,assets=ASSETS,panels=rows),indent=2,sort_keys=True)+'\n')
