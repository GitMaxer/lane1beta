import argparse,json,subprocess
from pathlib import Path
import torch
import probe,stable_probe
from stable import fit,scores
from ca1 import threshold
from ziwago.organism.trainer_handoff import runtime_source_sha256
SOURCES=('weather archive code 雨','weather archive code 晴','the artist greets the sailor','the sailor greets the artist','green branch beside warm stone','black cloud above red mountain','copper gate locked','copper gate unlocked')
UNKNOWN=('weather archive code 雪','the pilot greets the nurse','yellow sand below gray hill','silver door open')
@torch.no_grad()
def case(c,snapshot,q,i,state,noise,seed,arm,wh,model,t):
 c.load_runtime_state(snapshot,remove_missing_attributes=True,_transactional=False);h=c.life.hippo.episodic
 assert probe.clock(c)==32 and probe.weights(h)==wh
 c.learning_enabled=False;c.life.learning_enabled=False;c.spiking_language_loop.learning_enabled=False
 ach,ne,da=probe.STATES[state];c.chemistry.s.ach=ach;c.chemistry.s.ne=ne;c.chemistry.s.da=da
 for j in range(2):c.life.tick(c,q[j],hippocampal_learning_override=False)
 x=probe.perturb(q[i],seed,i,noise);orig=h._step_from_ec;orig_update=c.life._update_hippocampus;records=[];act=[]
 def step(*args,**kwargs):
  out=orig(*args,**kwargs);r=scores(model,dict(ec=probe.data(out.ec),ca3=probe.data(out.ca3)))['ca3']
  burst=max(0.,min(1.,r/max(t,1e-12)-1.))
  records.append(dict(native_da=float(out.vta_da_burst),native_ne=float(out.lc_ne_burst),candidate_da=burst,score=r,ec=probe.thash(out.ec),dg=probe.thash(out.dg),ca3=probe.thash(out.ca3),mismatch=float(out.mismatch)))
  if arm=='graded':out.vta_da_burst=burst
  return out
 def update(bundle,*args,**kwargs):
  before={k:float(bundle[k]) for k in ('ach','ne','da','da_phasic','ado')}
  result=orig_update(bundle,*args,**kwargs)
  after={k:float(bundle[k]) for k in before};act.append(dict(before=before,after=after))
  return result
 h._step_from_ec=step;c.life._update_hippocampus=update
 try:o=c.life.tick(c,x,hippocampal_learning_override=False)
 finally:del h._step_from_ec;del c.life._update_hippocampus
 assert probe.clock(c)==35 and probe.weights(h)==wh and len(records)==len(act)==1
 out=c.life._last_hippo.hippo;f=o.zone_event_frames[0]
 expected=records[0]['candidate_da'] if arm=='graded' else records[0]['native_da']
 assert abs(act[0]['after']['da_phasic']-act[0]['before']['da_phasic']-c.life.cfg.hippo_novelty_da_gain*expected)<1e-8
 assert act[0]['after']['ne']==act[0]['before']['ne'] and float(out.lc_ne_burst)==records[0]['native_ne']
 assert probe.thash(out.ec)==records[0]['ec'] and probe.thash(out.dg)==records[0]['dg'] and probe.thash(out.ca3)==records[0]['ca3']
 return dict(seed=seed,source=i,known=i<len(SOURCES),state=state,noise=noise,arm=arm,input_sha=probe.thash(x),rec=records[0],bundle=act[0],actual_burst=float(out.vta_da_burst),context_sha=probe.thash(h._context_ema),router_sha=probe.thash(f.router_input),mesh_sha=probe.thash(f.mesh_activity),spike_sha=probe.thash(f.spikes_by_zone),physical_ticks=3)
def run(a):
 assert subprocess.check_output(['git','-C',str(a.source),'rev-parse','HEAD'],text=True).strip()==probe.PIN
 assert not subprocess.check_output(['git','-C',str(a.source),'status','--porcelain','--untracked-files=no'],text=True).strip()
 assert {n:probe.digest((a.assets/'data/gpt2'/n).read_bytes()) for n in probe.ASSETS}==probe.ASSETS
 probe.SOURCES=SOURCES;probe.UNKNOWN=UNKNOWN;torch.set_num_threads(1);torch.set_num_interop_threads(1);runs=[]
 for seed in a.seeds:
  c=probe.core(a,seed);q=probe.cues(c);r,_,wh=probe.train(c,q);snap=c.export_runtime_state()
  f=[stable_probe.case(c,snap,q,i,state,0.,seed,0,wh) for i in range(len(SOURCES)) for state in probe.STATES]
  model=fit(f);cal=[stable_probe.case(c,snap,q,i,state,.10,seed,1,wh) for i in range(len(SOURCES)) for state in probe.STATES];t=threshold([scores(model,x)['ca3'] for x in cal])
  rows=[]
  for i in range(len(q)):
   for state in probe.STATES:
    for noise in ((0.,.20) if i<len(SOURCES) else (0.,)):
     for arm in ('stock','graded'):rows.append(case(c,snap,q,i,state,noise,seed,arm,wh,model,t))
  runs.append(dict(seed=seed,training=r,fit=f,calibration=cal,threshold=t,rows=rows,physical_ticks=32+sum(x['ticks'] for x in f+cal)+sum(x['physical_ticks'] for x in rows),local_ca3_writes=32));print(seed,t,len(rows),flush=True)
 with a.out.open('x') as f:json.dump(dict(source=probe.PIN,runtime_source_sha256=runtime_source_sha256(),asset_sha256=probe.ASSETS,sources=SOURCES,unknown=UNKNOWN,runs=runs,physical_ticks=sum(x['physical_ticks'] for x in runs),local_ca3_writes=sum(x['local_ca3_writes'] for x in runs)),f,ensure_ascii=False,allow_nan=False,separators=(',',':'));f.write('\n')
 print('done',sum(x['physical_ticks'] for x in runs))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--source',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--seeds',type=int,nargs='+',default=[131,132]);run(p.parse_args())
