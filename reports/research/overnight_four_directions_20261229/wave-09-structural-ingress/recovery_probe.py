import argparse,json,subprocess
from pathlib import Path
import torch
import scale_probe as original
import probe
from detail import detail_residual
from layout import ordered_layout,digest
from ziwago.organism.trainer_handoff import runtime_source_sha256
def run(a):
 assert subprocess.check_output(['git','-C',str(a.source),'rev-parse','HEAD'],text=True).strip()==probe.PIN
 assert not subprocess.check_output(['git','-C',str(a.source),'status','--porcelain','--untracked-files=no'],text=True).strip()
 assert {n:digest((a.assets/'data/gpt2'/n).read_bytes()) for n in probe.ASSETS}==probe.ASSETS
 torch.set_num_threads(1);torch.set_num_interop_threads(1);rows=[]
 for seed in (111,112,115,116):
  for i in range(len(original.PAIRS)):
   for side in (0,1):
    for arm in ('layout','layout_byte','detail','detail_byte'):
     original.ordered_layout=detail_residual if arm.startswith('detail') else ordered_layout
     r=original.case(a,seed,i,64,side,'layout_byte' if arm.endswith('_byte') else 'layout')
     r['arm']=arm;rows.append(r)
   print(seed,i,len(rows),flush=True)
 with a.out.open('x') as f:json.dump(dict(source=probe.PIN,runtime_source_sha256=runtime_source_sha256(),asset_sha256=probe.ASSETS,rows=rows,physical_ticks=2*len(rows)),f,allow_nan=False,ensure_ascii=False,separators=(',',':'));f.write('\n')
 print('done',len(rows),2*len(rows))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--source',type=Path,required=True);p.add_argument('--out',type=Path,required=True);run(p.parse_args())
