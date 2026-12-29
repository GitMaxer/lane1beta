import argparse,json,subprocess
from pathlib import Path
import numpy as np
import torch
import probe
from layout import view,raw,ordered_layout,digest
from ziwago.app.tokenizer import _GPT2_BYTE_ENCODER,_worker_bpe_state
from ziwago.cognition.language import query_preparation as qp
from ziwago.organism.trainer_handoff import runtime_source_sha256
PAIRS=(('tab indentation','\tledger value','    ledger value'),('terminal whitespace','ledger amount\t','ledger amount'),('line ending','ledger\r\namount','ledger\namount'),('column position','ledger    amount value','ledger amount    value'))
@torch.no_grad()
def case(a,seed,i,length,side,arm):
 c=probe.core(a,seed);name,l,r=PAIRS[i];prefix=('reference archive entry metadata '*((length+3)//4)).split()[:length]
 source=(' '.join(prefix)+'\n' if prefix else '')+(l,r)[side];receipt=view(c,source)
 nativeids=receipt['ids'];vocab,_,_=_worker_bpe_state();alt=[int(vocab[_GPT2_BYTE_ENCODER[x]]) for x in raw(c._id_to_token_raw,nativeids)]
 assert raw(c._id_to_token_raw,alt)==raw(c._id_to_token_raw,nativeids)
 ids=alt if arm.endswith('_byte') else nativeids
 original=qp.prepare_ordered_residual_input;tick0=c.life.tick;frames=[];ordered=[]
 def prep(core,prompt,native,*,token_ids=None,phase=None,event_aligned=False):
  if arm=='stock':return original(core,prompt,native,token_ids=token_ids,phase=phase,event_aligned=event_aligned)
  if arm.startswith('exact'):
   q,rep=original(core,prompt,native,token_ids=ids,phase=None,event_aligned=False)
  else:
   q,parts=ordered_layout(core,ids,native);rep={}
  ordered.append(probe.thash(q));return q,rep
 def tick(owner,x,*args,**kwargs):
  before=probe.clock(owner);o=tick0(owner,x,*args,**kwargs);assert probe.clock(owner)==before+1 and torch.equal(c.life.action_context,x)
  h=c.life._last_hippo.hippo;ctx=c.life.hippo.episodic._context_ema;f=o.zone_event_frames[0]
  frames.append(dict(tick=probe.clock(owner),sha={k:probe.thash(v) for k,v in dict(input=x,router=f.router_input,ec=h.ec,dg=h.dg,ca3=h.ca3,context=ctx,mesh=f.mesh_activity,spikes=f.spikes_by_zone).items()},vectors={k:probe.data(v) for k,v in dict(ec=h.ec,dg=h.dg,ca3=h.ca3,context=ctx).items()}));return o
 qp.prepare_ordered_residual_input=prep;c.life.tick=tick
 try:r0=c._prepare_language_query(source,c.compute_stimulus_vec64(c.encode_text(source)),fast=True,hippocampal_learning_override=False,query_preparation_mode='consistent')
 finally:qp.prepare_ordered_residual_input=original
 assert len(r0[1])==1 and len(frames)==2 and probe.clock(c)==2
 return dict(seed=seed,pair=i,length=length,side=side,arm=arm,source_sha=receipt['source_sha'],source_hex=receipt['source_hex'],native_ids=nativeids,alternative_ids=alt,ordered=ordered,query=probe.data(r0[0]),query_sha=probe.thash(r0[0]),frames=frames)
def run(a):
 assert subprocess.check_output(['git','-C',str(a.source),'rev-parse','HEAD'],text=True).strip()==probe.PIN
 assert not subprocess.check_output(['git','-C',str(a.source),'status','--porcelain','--untracked-files=no'],text=True).strip()
 assert {n:digest((a.assets/'data/gpt2'/n).read_bytes()) for n in probe.ASSETS}==probe.ASSETS
 torch.set_num_threads(1);torch.set_num_interop_threads(1);rows=[]
 for seed in (111,112):
  for length in (0,16,64):
   for i in range(len(PAIRS)):
    for side in (0,1):
     for arm in ('stock','exact','exact_byte','layout','layout_byte'):rows.append(case(a,seed,i,length,side,arm))
    print(seed,length,i,len(rows),flush=True)
 with a.out.open('x') as f:json.dump(dict(source=probe.PIN,runtime_source_sha256=runtime_source_sha256(),asset_sha256=probe.ASSETS,rows=rows,physical_ticks=2*len(rows)),f,allow_nan=False,ensure_ascii=False,separators=(',',':'));f.write('\n')
 print('done',len(rows),2*len(rows))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--source',type=Path,required=True);p.add_argument('--out',type=Path,required=True);run(p.parse_args())
