import argparse,json,random
from pathlib import Path
from hashlib import sha256
import torch,numpy as np
from ..vsa2_stage3.native_input import ROOT,ASSETS,clocks
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
from tools.probes.prepare_wave42_source_qualification import runtime_package_sha256
from . import axis_geometry,factors,bidirectional,public_chart

def run(seed,fp):
    torch.set_num_threads(1);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    assert all(sha256((ROOT/'data'/'gpt2'/p).read_bytes()).hexdigest()==v for p,v in ASSETS.items())
    c=Flat(ROOT,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
    try:
        start=clocks(c)
        axes=axis_geometry.run(c,seed,fp);print(seed,'axes',axes['arms'],flush=True)
        f,data,owner,mem,chosen=factors.run(c,seed,fp);print(seed,'factors',f,flush=True)
        chart=public_chart.run(c,data,seed,fp);print(seed,'public',chart,flush=True)
        assert clocks(c)==start;pin=owner.digest()
        bridge=bidirectional.run(c,data,mem,chosen,seed,fp);print(seed,'bridge',bridge,flush=True)
        assert owner.digest()==pin and clocks(c)==start
        return dict(seed=seed,runtime=runtime_package_sha256(ROOT),axes=axes,factors=f,chart=chart,bridge=bridge)
    finally:c.close()
def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--raw',type=Path,required=True);p.add_argument('--seeds',type=int,nargs='+',default=(8311,8317));a=p.parse_args();res=[]
    with a.raw.open('x') as f:
        for seed in a.seeds:
            res.append(run(seed,f));a.out.write_text(json.dumps(res,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main()
