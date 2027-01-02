import argparse,json,subprocess
from pathlib import Path
import torch
from probe import PIN,ASSETS,ANS,IO,core,train,digest
from tools.scalable_live import windows
from ziwago.organism.trainer_handoff import runtime_source_sha256
def run(a):
 assert subprocess.check_output(['git','-C',str(a.source),'rev-parse','HEAD'],text=True).strip()==PIN
 assert {n:digest((a.assets/'data/gpt2'/n).read_bytes()) for n in ASSETS}==ASSETS
 torch.set_num_threads(1);torch.set_num_interop_threads(1)
 c=core(a,81);small=[w for w in windows(IO,c,a.fixture,a.chunk,0,0) if w.row.answer in (ANS[0],ANS[8],ANS[11])]
 a.mode='consistent';r=[train(a,seed,arm,small) for seed in (81,82) for arm in ('stock','safe')]
 with a.out.open('x') as f:json.dump(dict(source=PIN,runtime_source_sha256=runtime_source_sha256(),runs=r,physical_ticks=sum(x['physical_ticks'] for x in r)),f,ensure_ascii=False,allow_nan=False,separators=(',',':'));f.write('\n')
 print('done',sum(x['physical_ticks'] for x in r))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--source',type=Path,required=True);p.add_argument('--fixture',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--chunk',type=int,default=2);run(p.parse_args())
