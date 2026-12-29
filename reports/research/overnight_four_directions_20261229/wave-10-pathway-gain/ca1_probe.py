import argparse,json,subprocess,random
from pathlib import Path
import numpy as np
import torch
import probe
from ca1 import fit,residual,threshold
from ziwago.organism.trainer_handoff import runtime_source_sha256
@torch.no_grad()
def train(c,q):
 h=c.life.hippo.episodic;ca1_before={k:probe.thash(getattr(h,k)) for k in ('w_ca3_ca1','w_ec_ca1')};rows=[]
 for epoch in range(6):
  h.reset_ca3_sequence()
  for i in range(len(probe.SOURCES)):
   n=h.n_stored;c.life.tick(c,q[i],hippocampal_learning_override=True);assert h.n_stored==n+1
   out=c.life._last_hippo.hippo
   rows.append(dict(epoch=epoch,source=i,ec=probe.data(out.ec),ca3=probe.data(out.ca3),native_mismatch=float(out.mismatch),native_da=float(out.vta_da_burst),tick=probe.clock(c)))
 assert ca1_before=={k:probe.thash(getattr(h,k)) for k in ca1_before} and probe.clock(c)==48
 return rows,ca1_before
@torch.no_grad()
def case(c,snapshot,q,i,state,noise,seed,w,t,weight_hash):
 c.load_runtime_state(snapshot,remove_missing_attributes=True,_transactional=False);h=c.life.hippo.episodic
 assert probe.clock(c)==48 and probe.weights(h)==weight_hash
 c.learning_enabled=False;c.life.learning_enabled=False;c.spiking_language_loop.learning_enabled=False;c.online_learning_enabled=False;c.dialogue_writes_enabled=False;c.external_online_learning_allowed=False
 ach,ne,da=probe.STATES[state];c.chemistry.s.ach=ach;c.chemistry.s.ne=ne;c.chemistry.s.da=da
 x=probe.perturb(q[i],seed,i,noise)
 c.life.tick(c,x,hippocampal_learning_override=False);assert probe.clock(c)==49 and probe.weights(h)==weight_hash and h.n_stored==48
 out=c.life._last_hippo.hippo;r=residual(w,probe.data(out.ca3),probe.data(out.ec))
 return dict(seed=seed,source=i,known=i<len(probe.SOURCES),state=state,noise=noise,input_sha=probe.thash(x),ec=probe.data(out.ec),ca3=probe.data(out.ca3),native_mismatch=float(out.mismatch),native_da=float(out.vta_da_burst),native_ne=float(out.lc_ne_burst),candidate_residual=r,candidate_alert=r>t,native_probes=h.vsa_dht.adaptive_num_probes(float(out.mismatch)))
def run(a):
 assert subprocess.check_output(['git','-C',str(a.source),'rev-parse','HEAD'],text=True).strip()==probe.PIN
 assert not subprocess.check_output(['git','-C',str(a.source),'status','--porcelain','--untracked-files=no'],text=True).strip()
 assert {n:probe.digest((a.assets/'data/gpt2'/n).read_bytes()) for n in probe.ASSETS}==probe.ASSETS
 torch.set_num_threads(1);torch.set_num_interop_threads(1);data=[];rows=[]
 for seed in a.seeds:
  c=probe.core(a,seed);q=probe.cues(c);r,ca1w=train(c,q);w=fit([x for x in r if x['epoch']<4]);cal=[residual(w,x['ca3'],x['ec']) for x in r if x['epoch']>=4];t=threshold(cal);snapshot=c.export_runtime_state();wh=probe.weights(c.life.hippo.episodic)
  data.append(dict(seed=seed,training=r,ca1_weights_unchanged=ca1w,calibration=cal,threshold=t,fit_shape=list(w.shape),fit_sha=probe.thash(w)))
  for i in range(len(q)):
   for state in probe.STATES:
    for noise in ((0.,.20) if i<len(probe.SOURCES) else (0.,)):rows.append(case(c,snapshot,q,i,state,noise,seed,w,t,wh))
  print(seed,t,len(rows),flush=True)
 with a.out.open('x') as f:json.dump(dict(source=probe.PIN,runtime_source_sha256=runtime_source_sha256(),asset_sha256=probe.ASSETS,sources=probe.SOURCES,unknown=probe.UNKNOWN,training=data,rows=rows,physical_ticks=48*len(data)+len(rows),local_ca3_writes=48*len(data)),f,ensure_ascii=False,allow_nan=False,separators=(',',':'));f.write('\n')
 print('done',len(rows),48*len(data)+len(rows))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--source',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--seeds',type=int,nargs='+',default=[119,120,121,122]);run(p.parse_args())
