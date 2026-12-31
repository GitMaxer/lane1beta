"""M45 actual Flat local opponent-path probe, same trained extra afferents and
raw teacher as M35. Two physical widened trees +/-M, bounded half difference
summed with unmodified stock dendritic conductance. Same cue M-only correction,
whole Gram sham and aligned sham. Not a biological or runtime-default claim.
"""
from pathlib import Path
import argparse,json,random
import numpy as np
import torch
from .benchmark_learned_flat import patterns,native
from .benchmark_scope_operator import Native,ASSETS
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();torch.set_num_threads(1);out={}
    for seed,width in ((45101,256),(45111,512)):
        random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);n=Native(a.assets,seed);tr,te,perm,sign=patterns(seed,width,n);assert len(tr)>=12 and len(te)>=4
        core=Flat(a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
        try:r=native(core,seed,width,tr,te[:4],perm,sign,opponent=True);out[str(seed)]=r;print(seed,r,flush=True)
        finally:core.close()
    a.out.write_text(json.dumps(dict(scope='actual small Flat paired opponent rich dendrites, preserved stock basal tree, matched source-conditioned learned afferents',assets=ASSETS,seeds=out),indent=2,sort_keys=True)+'\n')
