import argparse,json,random
from pathlib import Path
from hashlib import sha256
import torch,numpy as np
from ..vsa2_stage3.native_input import ROOT,ASSETS,clocks
from tools.probes.prepare_wave42_source_qualification import runtime_package_sha256
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
from . import microzones,composition

def run(seed,fp):
    torch.set_num_threads(1);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    assert all(sha256((ROOT/'data'/'gpt2'/p).read_bytes()).hexdigest()==v for p,v in ASSETS.items())
    c=Flat(ROOT,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
    try:
        start=clocks(c)
        axes=microzones.run(c,seed,fp);print(seed,'axes',axes['arms'],flush=True)
        result,*_=composition.run(c,seed,fp);print(seed,'composition',result,flush=True)
        assert clocks(c)==start
        return dict(seed=seed,runtime=runtime_package_sha256(ROOT),axes=axes,composition=result,physical_ticks=0)
    finally:c.close()
def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--raw',type=Path,required=True);p.add_argument('--seeds',type=int,nargs='+',default=(8311,8317));a=p.parse_args();res=[]
    with a.raw.open('x') as f:
        for seed in a.seeds:
            res.append(run(seed,f));a.out.write_text(json.dumps(res,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main()
