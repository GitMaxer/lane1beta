import argparse,json,subprocess
from pathlib import Path
import torch
import probe
from coordinate import aligned,retrieve_aligned
from ziwago.organism.trainer_handoff import runtime_source_sha256
@torch.no_grad()
def case(c,snapshot,q,i,state,noise,seed,arm,wh):
 c.load_runtime_state(snapshot,remove_missing_attributes=True,_transactional=False);h=c.life.hippo.episodic
 assert probe.clock(c)==32 and probe.weights(h)==wh
 c.learning_enabled=False;c.life.learning_enabled=False;c.spiking_language_loop.learning_enabled=False
 ach,ne,da=probe.STATES[state];c.chemistry.s.ach=ach;c.chemistry.s.ne=ne;c.chemistry.s.da=da
 x=probe.perturb(q[i],seed,i,noise);orig=h.ca3_retrieve;trace=[]
 def rec(cue,*args,**kwargs):
  if arm=='stock':out=orig(cue,*args,**kwargs);g=1.
  else:
   kind='center' if arm=='center' else 'bipolar'
   out,d=retrieve_aligned(h,cue,kind,init_only=arm=='init_only',slope=2. if arm=='bipolar_gain' else 0.);g=d['gain']
  trace.append(dict(cue_sha=probe.thash(cue),cue_pattern=probe.data((cue>=cue.mean(dim=-1,keepdim=True)).float()),actual_ach=float(h._ach),gain=g,output=probe.data(out)))
  return out
 h.ca3_retrieve=rec
 try:c.life.tick(c,x,hippocampal_learning_override=False)
 finally:del h.ca3_retrieve
 assert probe.clock(c)==33 and probe.weights(h)==wh and h.n_stored==32 and len(trace)==1
 o=c.life._last_hippo.hippo
 return dict(seed=seed,source=i,state=state,noise=noise,arm=arm,input_sha=probe.thash(x),ec_sha=probe.thash(o.ec),dg_sha=probe.thash(o.dg),ca3_sha=probe.thash(o.ca3),trace=trace[0],ca3=probe.data(o.ca3),mismatch=float(o.mismatch),novelty=float(o.vta_da_burst))
def run(a):
 assert subprocess.check_output(['git','-C',str(a.source),'rev-parse','HEAD'],text=True).strip()==probe.PIN
 assert not subprocess.check_output(['git','-C',str(a.source),'status','--porcelain','--untracked-files=no'],text=True).strip()
 assert {n:probe.digest((a.assets/'data/gpt2'/n).read_bytes()) for n in probe.ASSETS}==probe.ASSETS
 torch.set_num_threads(1);torch.set_num_interop_threads(1);records=[];rows=[]
 for seed in a.seeds:
  c=probe.core(a,seed);q=probe.cues(c);r,_,wh=probe.train(c,q);snap=c.export_runtime_state()
  records.append(dict(seed=seed,records=r,refs=[x['pattern'] for x in r if x['epoch']==3],weights=wh))
  for i in range(len(probe.SOURCES)):
   for state in probe.STATES:
    for noise in (0.,.20):
     for arm in ('stock','center','bipolar','init_only','bipolar_gain'):rows.append(case(c,snap,q,i,state,noise,seed,arm,wh))
   print(seed,i,len(rows),flush=True)
 with a.out.open('x') as f:json.dump(dict(source=probe.PIN,runtime_source_sha256=runtime_source_sha256(),asset_sha256=probe.ASSETS,sources=probe.SOURCES,training=records,rows=rows,physical_ticks=32*len(records)+len(rows),local_ca3_writes=32*len(records)),f,ensure_ascii=False,allow_nan=False,separators=(',',':'));f.write('\n')
 print('done',len(rows),32*len(records)+len(rows))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--source',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--seeds',type=int,nargs='+',default=[117,118,129,130]);run(p.parse_args())
