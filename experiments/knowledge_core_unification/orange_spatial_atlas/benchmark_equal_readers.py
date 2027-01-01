"""A51 equal-input A/B ablation. A49's B had only C; B now receives the
same two independently supplied known role coordinates as A, never target.
Actual paired repeated A50 seeds, plus new seed panel. No runtime."""
import argparse,json,sys
from pathlib import Path
import torch
from .benchmark_crossed_readers import run,verify,BLUE_SHA,FAST
from .benchmark_hybrid_readers import charts
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--blue',type=Path,required=True);a=p.parse_args()
    verify(a.blue/'geometry.py',BLUE_SHA);verify(a.blue/'fast.py',FAST)
    sys.path.insert(0,str(a.blue.parent.resolve()));from blue_pinned.geometry import Geometry
    from blue_pinned.fast import WalshGeometry
    class Blue:pass
    Blue.Geometry=Geometry;Blue.WalshGeometry=WalshGeometry
    torch.set_num_threads(1);out=[]
    for seed,access in [(11001,'same_roles'),(11002,'same_roles'),(11003,'same_roles'),(11101,'C_only'),(11101,'same_roles')]:
        r=run(seed,a.assets,Blue,extra=charts,include={'orange_local','blue_walsh','hmt64','dense64','hybrid_8','hybrid_16','hybrid_28'},reader_access=access)
        out.append(r);Path(__file__).with_name('A51_RESULTS.json').write_text(json.dumps(dict(scope='paired source evidence A/B access, existing A50 plus fresh paired seed, no native ticks',rows=out,complete=len(out)==5),indent=2,sort_keys=True)+'\n')
