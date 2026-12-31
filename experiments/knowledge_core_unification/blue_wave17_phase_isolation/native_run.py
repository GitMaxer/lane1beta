"""Actual matched phase projection experiment, all native vocab unconstrained."""
import argparse,json,time
from pathlib import Path
from hashlib import sha256
from ..blue_wave17_native_policy import native_profiles
from .projection import scoped,MODES

def run(seed,assets,directory,projection,source_arm='stock'):
    directory.mkdir(parents=True,exist_ok=True);receipt=[];out=directory/(projection+'.json');start=time.monotonic()
    try:
        with scoped(projection,seed+291,receipt)as mask:native_profiles.run(seed,assets,out,(source_arm,),3,profile='fullwindow_bank')
    finally:
        data=dict(seed=seed,projection=projection,source_arm=source_arm,mask_sha256=sha256(mask.tobytes()).hexdigest()if 'mask'in locals()else None,observations=receipt,elapsed=time.monotonic()-start)
        (directory/(projection+'.projection.json')).write_text(json.dumps(data,indent=2))

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--seed',type=int,required=True);p.add_argument('--outdir',type=Path,required=True);p.add_argument('--projection',choices=MODES,required=True);p.add_argument('--source-arm',choices=native_profiles.ARMS,default='stock');a=p.parse_args();run(a.seed,a.assets,a.outdir,a.projection,a.source_arm)
