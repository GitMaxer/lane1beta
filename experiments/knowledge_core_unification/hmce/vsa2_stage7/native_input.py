"""Stage7 native BPE + 64D typing and public chart transport on exact Wave16."""
import argparse,json,random
import numpy as np
import torch
from pathlib import Path
from hashlib import sha256
from ..vsa2_stage3.native_input import ROOT,ASSETS,clocks
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
from tools.probes.prepare_wave42_source_qualification import runtime_package_sha256
from .axis_coverage import run as coverage
from .chart_transport import run as chart
def run(seed,fp):
    torch.set_num_threads(1);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    assert all(sha256((ROOT/'data'/'gpt2'/p).read_bytes()).hexdigest()==v for p,v in ASSETS.items())
    c=Flat(ROOT,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
    try:
        assert set(c._id_to_token_raw)==set(range(50257))
        start=clocks(c)
        r=coverage(c,seed,fp);print(seed,'axes',r,flush=True)
        s=chart(c,seed,fp);print(seed,'charts',{k:(v['acquisition']['status'],v['held']) for k,v in s['arms'].items()},flush=True)
        assert clocks(c)==start
        return dict(seed=seed,runtime=runtime_package_sha256(ROOT),device='CPU',coverage=r,chart=s,clock_before=start,clock_after=clocks(c))
    finally:c.close()
def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--raw',type=Path,required=True);p.add_argument('--seeds',type=int,nargs='+',default=(8311,8317));a=p.parse_args()
    res=[]
    with a.raw.open('x') as f:
        for seed in a.seeds:
            res.append(run(seed,f));f.flush();a.out.write_text(json.dumps(res,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main()
