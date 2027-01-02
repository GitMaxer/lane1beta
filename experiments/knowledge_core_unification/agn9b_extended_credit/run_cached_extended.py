"""Run unchanged extended native experiment with bounded exact math cache.
No physical exposure skipped. Native cache parity is a separate preflight.
"""
import argparse,json,tempfile
from pathlib import Path
import torch
from pack_cache import scoped_pack_cache
from native_extended import run
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--seed',type=int,required=True);p.add_argument('--columns',type=int,default=4);p.add_argument('--neurons',type=int,default=64);p.add_argument('--device',choices=('cpu','cuda'),default='cpu');p.add_argument('--quick',action='store_true');p.add_argument('--output',type=Path,required=True);a=p.parse_args();torch.set_num_threads(1)
 if a.device=='cuda' and not torch.cuda.is_available():raise RuntimeError('actual CUDA missing')
 with tempfile.TemporaryDirectory() as t:
  with scoped_pack_cache(8) as cache:r=run(a.seed,Path(t),a.columns,a.neurons,a.device,a.quick);r['pack_cache']=cache.stats()
 a.output.write_text(json.dumps(r,allow_nan=False,indent=2)+'\n');print({k:v for k,v in r.items() if k not in ('phase_panels','training','held','transfer')},flush=True)
