import argparse,json,subprocess
from pathlib import Path
import torch
import probe
from probe import case,PIN,ASSETS,digest
original_core=probe.core
def with_vocab(a,seed,*,train=False):
 c=original_core(a,seed,train=True)
 c.spiking_language_loop.ensure_tokens(sorted(c._id_to_token_raw))
 assert len(c.spiking_language_loop.token_ids)==50257
 c.learning_enabled=False;c.life.learning_enabled=False;c.spiking_language_loop.learning_enabled=False;c.online_learning_enabled=False;c.dialogue_writes_enabled=False;c.external_online_learning_allowed=False
 return c
probe.core=with_vocab
from ziwago.organism.trainer_handoff import runtime_source_sha256
def run(a):
 assert subprocess.check_output(['git','-C',str(a.source),'rev-parse','HEAD'],text=True).strip()==PIN
 assert not subprocess.check_output(['git','-C',str(a.source),'status','--porcelain','--untracked-files=no'],text=True).strip()
 assert {n:digest((a.assets/'data/gpt2'/n).read_bytes()) for n in ASSETS}==ASSETS
 torch.set_num_threads(1);torch.set_num_interop_threads(1);rows=[]
 for seed in a.seeds:
  for i in (0,2,8,19):
   for side in (0,1):
    for arm in ('native','consistent','exact','layout'):
     rows.append(case(a,seed,i,side,arm,public=True));print(seed,i,side,arm,rows[-1]['output'],flush=True)
 with a.out.open('x') as f:json.dump(dict(source=PIN,runtime_source_sha256=runtime_source_sha256(),asset_sha256=ASSETS,rows=rows,physical_ticks=sum(len(r['frames']) for r in rows)),f,ensure_ascii=False,allow_nan=False,separators=(',',':'));f.write('\n')
 print('done',len(rows),sum(len(r['frames']) for r in rows))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--source',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--seeds',type=int,nargs='+',default=[105,106]);run(p.parse_args())
