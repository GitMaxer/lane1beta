"""Actual latest-common Flat and new source-separated native experiments."""
import argparse,json
from pathlib import Path
from ..vsa2_stage12.semantic import make,data_for
from ..vsa2_stage11 import composition as co
from ..vsa2_stage3.native_input import ROOT
from ..vsa2_stage11.speech import run as speech
from tools.probes.prepare_wave42_source_qualification import runtime_package_sha256
from .session import Session
from . import composition,switch

def run(seed,fp):
    c=make(seed)
    try:
        data=data_for(c);owner,mem,_,writes=co.acquire(data,seed);hpin=owner.digest()
        s=Session(c,seed,fp);result,p,rotate=composition.run(s,data,owner,mem)
        comp_ticks=s.ticks;challenge=switch.run(s);switch_ticks=s.ticks-comp_ticks
        g=speech(c,s.reset,s.p0,p,rotate,seed,fp)
        s.end();assert owner.digest()==hpin
        out=dict(seed=seed,runtime=runtime_package_sha256(ROOT),source_observations=len(data),source_writes=writes,composition=result,composition_ticks=comp_ticks,
                 switch=challenge,switch_ticks=switch_ticks,speech=g,physical_ticks=s.ticks+g['physical_ticks'],rollback_exact=True,owner_unchanged=True)
        print(seed,'complete',out['physical_ticks'],flush=True);return out
    finally:c.close()

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--raw',type=Path,required=True);p.add_argument('--seeds',type=int,nargs='+',default=(8311,8317));a=p.parse_args();res=[]
    with a.raw.open('x') as f:
        for seed in a.seeds:res.append(run(seed,f));a.out.write_text(json.dumps(res,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main()
