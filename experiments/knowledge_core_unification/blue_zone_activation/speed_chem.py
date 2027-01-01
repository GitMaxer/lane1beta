"""One physical tick cost with chemistry-sensitive gate across all arms."""
import argparse,json
from pathlib import Path
from . import speed
from .chem_gate import ChemReader
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--seeds',type=int,nargs='+',default=[12079,12083]);a=p.parse_args()
    speed.LazyReader=ChemReader
    res=[]
    for seed in a.seeds:
        res.append(speed.run(seed,a.assets));a.out.write_text(json.dumps(res,allow_nan=False));print(seed,flush=True)
