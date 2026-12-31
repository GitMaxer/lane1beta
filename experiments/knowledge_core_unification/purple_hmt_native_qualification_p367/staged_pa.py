"""P370: separate exact HMT2 + staged sparse PA candidate qualification.
P362 algorithm is reused as a consumer, under this new independently pinned
candidate package. Self-generated local checkpoint bytes are separately pinned.
No historical guard/manifest or native runtime default is changed.
"""
import argparse,json,random
from hashlib import sha256
from pathlib import Path
import numpy as np
from .birth import RUNTIMES,ASSETS
from ..purple_vsa2_live_staged_sparse_pa_p362.native import run
from tools.probes.prepare_wave42_source_qualification import runtime_package_sha256
STAGED_RUNTIMES={'hmt2':RUNTIMES['staged'],'hmt3':('668e8ab70093e1a8ca67f927e30e5d7707268112d75b7d3d43abb8c5f0ec825c',237)}
CHECKPOINTS={12109:'191d545a1332ab28ae85b0d3481cbb7dd3d3a0e6bdff8fbcb84ad23ca29d3ece',12119:'0622d5bb2bc46236bd22a5c1bdc5897cfdb4d92e0e54dce04f6a4861830e8ad1',11867:'bfb5aa7a0a32518939dda9d1c0b10f5e2b08e69ad810a6c8cd907bc28227a6ae'}
def file_sha(path):
 h=sha256()
 with path.open('rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
 return h.hexdigest()
def main():
 import torch,ziwago
 from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
 p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--seed',type=int,choices=CHECKPOINTS,required=True);p.add_argument('--root',type=Path,required=True);p.add_argument('--mode',choices=STAGED_RUNTIMES,default='hmt2');p.add_argument('--out',type=Path,required=True);a=p.parse_args()
 runtime=runtime_package_sha256(a.root);assert runtime==STAGED_RUNTIMES[a.mode] and Path(ziwago.__file__).resolve().parents[1]==a.root.resolve()
 assert file_sha(a.checkpoint)==CHECKPOINTS[a.seed]
 for f,h in ASSETS.items():assert file_sha(a.assets/'data/gpt2'/f)==h
 seed=a.seed;torch.set_num_threads(1);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);core=Flat(a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
 try:
  r=run(core,torch,a.checkpoint,'staged-pa',a.out.with_suffix('.journal.json'),runtime)
  a.out.write_text(json.dumps(dict(scope='P370 staged sparse actual PA; exposed diagnostic owners',mode=a.mode,seed=seed,runtime=runtime,assets=ASSETS,checkpoint_sha=CHECKPOINTS[seed],result=r),indent=2,sort_keys=True,allow_nan=False)+'\n')
 finally:core.close()
if __name__=='__main__':main()
