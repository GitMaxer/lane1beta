"""Matched same-warm-state fixed angle reference; no dynamic chemistry input."""
import argparse,json,subprocess
from pathlib import Path
import torch
import natural
from probe import PIN,ASSETS,digest
from gate import gate
from ziwago.organism.trainer_handoff import runtime_source_sha256
def fixed(native,sensory,ach):return gate(native,sensory,.5,enabled=False)
def run(a):
 assert subprocess.check_output(['git','-C',str(a.source),'rev-parse','HEAD'],text=True).strip()==PIN
 assert not subprocess.check_output(['git','-C',str(a.source),'status','--porcelain','--untracked-files=no'],text=True).strip()
 assert {n:digest((a.assets/'data/gpt2'/n).read_bytes()) for n in ASSETS}==ASSETS
 torch.set_num_threads(1);torch.set_num_interop_threads(1)
 natural.gate=fixed;rows=[]
 for seed in (85,86):
  for source in natural.SOURCES:
   for hist in natural.HISTORY:
    r=natural.case(a,seed,source,hist,'gated');r['arm']='fixed';rows.append(r)
   print(seed,source,len(rows),flush=True)
 with a.out.open('x') as f:json.dump(dict(source=PIN,runtime_source_sha256=runtime_source_sha256(),asset_sha256=ASSETS,warm=a.warm,rows=rows,physical_ticks=(a.warm+2)*len(rows)),f,allow_nan=False,separators=(',',':'));f.write('\n')
 print('done',len(rows),(a.warm+2)*len(rows))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--source',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--warm',type=int,default=64);run(p.parse_args())
