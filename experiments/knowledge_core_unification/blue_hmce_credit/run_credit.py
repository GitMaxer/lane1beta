"""Full native source-history acquisition, no target-aware geometry."""
import argparse,contextlib,hashlib,json,random,resource,time
from pathlib import Path
import numpy as np
import run_native as rn,native_adapter as na,source_panel as sp
from live_contrast import LiveScope
from source_history import History
SEED=3413;ARMS=(('stock','stock'),('adaptive','stock'),('adaptive','contrast'),('adaptive','sham'))
def req(v,m):
 if not v:raise RuntimeError(m)
def sha(b):return hashlib.sha256(b).hexdigest()
def main():
 p=argparse.ArgumentParser();p.add_argument('--repo',required=True,type=Path);p.add_argument('--assets',required=True,type=Path);p.add_argument('--out',required=True,type=Path);a=p.parse_args()
 pins=json.loads(Path(__file__).with_name('SOURCE_PINS.json').read_text())
 req(all(sha(Path(m.__file__).read_bytes())==pins[n]for m,n in ((rn,'run_native.py'),(na,'native_adapter.py'),(sp,'source_panel.py'))),'frozen native adapter/source runner')
 sp.IDENTITIES=('Robert','Linda','George','Susan');sp.IDENTITY_IDS=(5199,21776,4502,14919);sp.ATTRS={'Robert':(4,'glass','smooth'),'Linda':(8,'wood','rough'),'George':(6,'metal','rough'),'Susan':(10,'cloth','smooth')}
 torch,Flat,Pair,GenerationCase,score_raw,nr,observe=rn.ar.source(a.repo.resolve(),a.assets.resolve())
 torch.set_num_threads(1);torch.set_num_interop_threads(1);random.seed(SEED);np.random.seed(SEED);torch.manual_seed(SEED);start=time.monotonic()
 def guard():req(time.monotonic()-start<3600 and resource.getrusage(resource.RUSAGE_SELF).ru_maxrss<=2936012 and rn.ar.available()>=1572864,'bounded disposable native owner')
 core=Flat(root=a.assets.resolve(),workers=1,cpu_threads=1,seed=SEED,cortical_shape=(4,256),speech_representation='coincidence',collect_telemetry=False)
 try:
  ids=list(range(50257));core.spiking_language_loop.ensure_tokens(ids);nr.check_vocab(core,ids)
  sources=sp.sources('A')+sp.negatives();rows=rn.freeze(core,sources);A=[r for r in rows if r['split']!='negative'];neg=[r for r in rows if r['split']=='negative']
  # Negatives carry a prior literal in unsupported grammar, no teacher labels.
  atlas,fit=na.make_atlas('A',seed=SEED)
  snapshot=core.export_runtime_state();owner=nr.digest(core);W=nr.data_sha256(core.spiking_language_loop.w_projector);tr=torch.get_rng_state().clone();py=random.getstate();npr=np.random.get_state()
  def restore():
   core.load_runtime_state(snapshot,remove_missing_attributes=True);torch.set_rng_state(tr);random.setstate(py);np.random.set_state(npr)
   req(nr.digest(core)==owner and nr.data_sha256(core.spiking_language_loop.w_projector)==W and core.chemistry.tick==0,'same exact pristine owner restore')
  with a.out.open('x')as file:
   def emit(r):
    file.write(json.dumps(r,separators=(',',':'),allow_nan=False,sort_keys=True)+'\n');file.flush()
   emit(dict(stage='start',seed=SEED,runtime=rn.ar.RUNTIME,owner=owner,W=W,fit=fit,arms=ARMS,cases=rows,pins=pins))
   for sensory,mode in ARMS:
    guard();restore();name=sensory+'_'+mode;history=History(core.spiking_language_loop,[s for s in sources if s.split=='train'])
    log=lambda r:emit(dict(r,arm=name,sensory=sensory,local=mode))
    log(dict(stage='arm_start',owner=owner,clock=0));before=rn.panel(core,A,ids,nr,observe,GenerationCase,score_raw,'pre-A',sensory,atlas,sources,log,guard)
    for wave in (1,2,3):
     schedule=sp.schedule(A,wave);scope=LiveScope(core.spiking_language_loop,mode,log,history)
     with na.NativeScope(core,atlas,sensory,sources,log,training=True).scope()as sense:
      with rn.a2917.observe_training(core,Flat,'stock',schedule,wave,log,nr,guard):
       t=rn.ar.train(core,Pair,schedule,wave,scope,log,guard)
     req(sense.calls==len(schedule) and t['physical_ticks']==320 and history.pending is None,'exact native source/physical train schedule')
    after=rn.panel(core,A,ids,nr,observe,GenerationCase,score_raw,'post-A',sensory,atlas,sources,log,guard)
    negative=rn.panel(core,neg,ids,nr,observe,GenerationCase,score_raw,'negative',sensory,atlas,sources,log,guard)
    log(dict(stage='arm_terminal',status='COMPLETE',pre=rn.summary(before),post=rn.summary(after),negative=rn.summary(negative),strict=all(r['exact'] for r in after.values()),history=history.counts,owner=nr.digest(core),clock=int(core.chemistry.tick)))
    restore();log(dict(stage='arm_restored',owner=nr.digest(core),clock=0))
   emit(dict(stage='terminal',status='COMPLETE',owner=nr.digest(core),wall=time.monotonic()-start,release_permitted=False))
 finally:core.close()
if __name__=='__main__':main()
