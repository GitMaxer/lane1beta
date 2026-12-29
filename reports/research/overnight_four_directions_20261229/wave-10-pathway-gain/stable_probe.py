import argparse,json,subprocess
from pathlib import Path
import torch
import probe
from stable import fit,scores
from ca1 import threshold
from ziwago.organism.trainer_handoff import runtime_source_sha256
@torch.no_grad()
def case(c,snapshot,q,i,state,noise,seed,warm,wh):
 c.load_runtime_state(snapshot,remove_missing_attributes=True,_transactional=False);h=c.life.hippo.episodic
 assert probe.clock(c)==32 and probe.weights(h)==wh
 c.learning_enabled=False;c.life.learning_enabled=False;c.spiking_language_loop.learning_enabled=False
 ach,ne,da=probe.STATES[state];c.chemistry.s.ach=ach;c.chemistry.s.ne=ne;c.chemistry.s.da=da
 # Same preceding history for every source; no class information in warm-up.
 for j in range(warm):c.life.tick(c,q[j%len(probe.SOURCES)],hippocampal_learning_override=False)
 x=probe.perturb(q[i],seed,i,noise);c.life.tick(c,x,hippocampal_learning_override=False)
 assert probe.clock(c)==33+warm and probe.weights(h)==wh and h.n_stored==32
 out=c.life._last_hippo.hippo
 return dict(seed=seed,source=i,known=i<len(probe.SOURCES),state=state,noise=noise,warm=warm,ticks=warm+1,source_sha=probe.thash(x),ec=probe.data(out.ec),ca3=probe.data(out.ca3),native_mismatch=float(out.mismatch),native_da=float(out.vta_da_burst),native_ne=float(out.lc_ne_burst))
def run(a):
 assert subprocess.check_output(['git','-C',str(a.source),'rev-parse','HEAD'],text=True).strip()==probe.PIN
 assert not subprocess.check_output(['git','-C',str(a.source),'status','--porcelain','--untracked-files=no'],text=True).strip()
 assert {n:probe.digest((a.assets/'data/gpt2'/n).read_bytes()) for n in probe.ASSETS}==probe.ASSETS
 torch.set_num_threads(1);torch.set_num_interop_threads(1);runs=[]
 for seed in a.seeds:
  c=probe.core(a,seed);q=probe.cues(c);r,b,wh=probe.train(c,q);snap=c.export_runtime_state()
  f=[case(c,snap,q,i,state,0.,seed,0,wh) for i in range(len(probe.SOURCES)) for state in probe.STATES]
  model=fit(f);cal=[case(c,snap,q,i,state,.10,seed,1,wh) for i in range(len(probe.SOURCES)) for state in probe.STATES]
  for x in f+cal:x['score']=scores(model,x)
  th={k:threshold([x['score'][k] for x in cal]) for k in ('ca3','ec_subspace')}
  rows=[case(c,snap,q,i,state,noise,seed,2,wh) for i in range(len(q)) for state in probe.STATES for noise in ((0.,.20) if i<len(probe.SOURCES) else (0.,))]
  for x in rows:x['score']=scores(model,x);x['alert']={k:x['score'][k]>th[k] for k in th}
  runs.append(dict(seed=seed,train=r,fit=f,calibration=cal,thresholds=th,rows=rows,physical_ticks=32+sum(x['ticks'] for x in f+cal+rows),local_ca3_writes=32))
  print(seed,th,len(rows),flush=True)
 with a.out.open('x') as f:json.dump(dict(source=probe.PIN,runtime_source_sha256=runtime_source_sha256(),asset_sha256=probe.ASSETS,sources=probe.SOURCES,unknown=probe.UNKNOWN,runs=runs,physical_ticks=sum(x['physical_ticks'] for x in runs),local_ca3_writes=sum(x['local_ca3_writes'] for x in runs)),f,ensure_ascii=False,allow_nan=False,separators=(',',':'));f.write('\n')
 print('done',sum(x['physical_ticks'] for x in runs))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--source',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--seeds',type=int,nargs='+',default=[125,126]);run(p.parse_args())
