"""Bounded full 8×512 actual native default population qualification.
Use same exact scaled native adapter, three fixed history anchors rather than
claiming a full training run. No model checkpoint or decoder training.
"""
import argparse,json,tempfile
from pathlib import Path
import torch
import scaled_scan
scaled_scan.PHASES=(1,34,144)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--seed',type=int,required=True);p.add_argument('--stochastic',type=int,choices=(0,1),default=1);p.add_argument('--output',type=Path,required=True);p.add_argument('--quick',action='store_true');a=p.parse_args();torch.set_num_threads(1)
 with tempfile.TemporaryDirectory() as t:r=scaled_scan.run(a.seed,Path(t),8,512,bool(a.stochastic),a.quick);a.output.write_text(json.dumps(r,allow_nan=False,indent=2))
