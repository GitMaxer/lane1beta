import argparse,json,subprocess
from pathlib import Path
import torch
import probe
from pathway import retrieve,gain
from ziwago.organism.trainer_handoff import runtime_source_sha256
@torch.no_grad()
def case(c,snapshot,qs,seed,i,state,noise,arm,weights0,n_stored):
 c.load_runtime_state(snapshot,remove_missing_attributes=True,_transactional=False);h=c.life.hippo.episodic
 assert probe.clock(c)==32 and probe.weights(h)==weights0 and h.n_stored==n_stored
 c.learning_enabled=False;c.life.learning_enabled=False;c.spiking_language_loop.learning_enabled=False
 ach,ne,da=probe.STATES[state];c.chemistry.s.ach=ach;c.chemistry.s.ne=ne;c.chemistry.s.da=da
 q=probe.perturb(qs[i],seed,i,noise);orig=h.ca3_retrieve;trace=[]
 def fn(x,*args,**kwargs):
  if arm=='stock':out=orig(x,*args,**kwargs);g=1.
  elif arm=='all_memory':
   # Matched control: also scale associative term. Do not write to live
   # weights; use detached copy for explicit equation, including exact dwell.
   g=gain(h._ach,2.);a=x.clone();ado=float(h.adenosine);n=max(2,int(h.cfg.ca3_steps*(1.5-.5*h._ach+.5*.5*(1.-h.theta_osc()))*(1+.5*ado)))
   assoc=x@h.w_ca3_assoc.t();cg=kwargs.get('cue_gain',args[0] if args else .1)
   for _ in range(n):
    rec=a@h.w_ca3.t();seq=a@h.w_ca3_seq.t();a=torch.tanh(2.*g*rec+.35*g*seq+2.*g*assoc+cg*x)
   out=(a>0).float()
  else:
   out,d=retrieve(h,x,*args,**kwargs,slope=.5 if arm=='weak' else 2.);g=d['gain']
  trace.append(dict(cue_sha=probe.thash(x),cue=probe.data(x),gain=g,ach=float(h._ach),assoc_drive=float((x@h.w_ca3_assoc.t()).norm()),output=probe.data(out)))
  return out
 h.ca3_retrieve=fn
 try:c.life.tick(c,q,hippocampal_learning_override=False)
 finally:del h.ca3_retrieve
 assert probe.clock(c)==33 and probe.weights(h)==weights0 and h.n_stored==n_stored and len(trace)==1
 out=c.life._last_hippo.hippo
 return dict(seed=seed,source=i,target=i+4,state=state,noise=noise,arm=arm,input_sha=probe.thash(q),ec_sha=probe.thash(out.ec),dg_sha=probe.thash(out.dg),ca3_sha=probe.thash(out.ca3),trace=trace[0],ca3=probe.data(out.ca3),mismatch=float(out.mismatch),novelty=float(out.vta_da_burst))
def run(a):
 assert subprocess.check_output(['git','-C',str(a.source),'rev-parse','HEAD'],text=True).strip()==probe.PIN
 assert not subprocess.check_output(['git','-C',str(a.source),'status','--porcelain','--untracked-files=no'],text=True).strip()
 assert {n:probe.digest((a.assets/'data/gpt2'/n).read_bytes()) for n in probe.ASSETS}==probe.ASSETS
 torch.set_num_threads(1);torch.set_num_interop_threads(1);training=[];rows=[]
 for seed in a.seeds:
  c=probe.core(a,seed);q=probe.cues(c);r,before,after=probe.train(c,q);h=c.life.hippo.episodic
  refs=[x for x in r if x['epoch']==3];assert len(refs)==8;n=h.n_stored;assoc0=probe.thash(h.w_ca3_assoc)
  for rep in range(2):
   for i in range(4):
    h.reset_ca3_sequence();h.ca3_store_pair(torch.tensor(refs[i]['cue']),torch.tensor(refs[i+4]['cue']))
  assert h.n_stored==n+8 and assoc0!=probe.thash(h.w_ca3_assoc)
  wh=probe.weights(h);ss=c.export_runtime_state()
  training.append(dict(seed=seed,records=r,refs=[x['pattern'] for x in refs],physical_ticks=32,physical_ca3_writes=n,detached_assoc_writes=8,before=after,after=wh))
  for i in range(4):
   for state in probe.STATES:
    for noise in (0.,.20):
     for arm in ('stock','weak','wide','all_memory'):rows.append(case(c,ss,q,seed,i,state,noise,arm,wh,n+8))
  print(seed,len(rows),flush=True)
 with a.out.open('x') as f:json.dump(dict(source=probe.PIN,runtime_source_sha256=runtime_source_sha256(),asset_sha256=probe.ASSETS,sources=probe.SOURCES,training=training,rows=rows,physical_ticks=32*len(training)+len(rows),physical_ca3_writes=32*len(training),detached_assoc_writes=8*len(training)),f,ensure_ascii=False,allow_nan=False,separators=(',',':'));f.write('\n')
 print('done',len(rows),32*len(training)+len(rows))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--source',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--seeds',type=int,nargs='+',default=[123,124]);run(p.parse_args())
