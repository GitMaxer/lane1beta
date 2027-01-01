"""Re-run a specified arm with matched actual zone chemistry sensitivity.
Fresh owners, same seeds and exact original source/train schedules; native
metrics are kept distinct from first comparison. No altered answer targets."""
import argparse
from pathlib import Path
from . import native
from .chem_gate import ChemReader
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int,required=True);p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--mode',choices=('embedded','external','factorized'),default='external');a=p.parse_args()
    native.ARMS=(a.mode,)
    native.Reader=ChemReader
    native.run(a.seed,a.assets,a.out)
