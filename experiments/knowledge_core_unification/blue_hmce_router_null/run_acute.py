"""One stock-trained native owner; matched post-cleanup acute source-only variants."""
import argparse,base64,contextlib,hashlib,json,random,resource,time
from pathlib import Path
import numpy as np
import run_native as rn
import native_adapter as pre
import post_cleanup_adapter as post
import source_panel as sp
from router_null import rotate
SEED=3451
ARMS=('stock','global_adaptive','global_sham','null_adaptive','null_sham')
def require(v,m):
 if not v:raise RuntimeError(m)
def sha(b):return hashlib.sha256(b).hexdigest()
def receipt(z):
 x=np.ascontiguousarray(z.detach().cpu().numpy(),dtype='<f4');b=x.tobytes();return dict(shape=list(x.shape),dtype='<f4',sha256=sha(b),b64=base64.b64encode(b).decode())
@contextlib.contextmanager
def candidate(core,arm):
 old=pre.transport
 if arm.startswith('null_'):
  def transport(q,d,mode):
   R=core.moe_cortex.w_router.detach().cpu().numpy().copy();y,r=rotate(q,d,R,sham=arm=='null_sham');r['router']=receipt(core.moe_cortex.w_router);r['theta']=receipt(core.moe_cortex.homeostatic_expert_theta);return y,r
  pre.transport=transport
 try:yield
 finally:pre.transport=old
def main():
 p=argparse.ArgumentParser();p.add_argument('--repo',type=Path,required=True);p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
 pins=json.loads(Path(__file__).with_name('SOURCE_PINS.json').read_text());require(all(sha(Path(m.__file__).read_bytes())==pins[n]for m,n in ((rn,'run_native.py'),(pre,'native_adapter.py'),(post,'post_cleanup_adapter.py'),(sp,'source_panel.py'))),'frozen native seam')
 sp.IDENTITIES=('Alice','Harry','Emily','David');sp.ATTRS={'Alice':(4,'glass','rough'),'Harry':(8,'cloth','smooth'),'Emily':(6,'metal','smooth'),'David':(10,'wood','rough')}
 torch,Flat,Pair,GenerationCase,score_raw,nr,observe=rn.ar.source(a.repo.resolve(),a.assets.resolve());torch.set_num_threads(1);torch.set_num_interop_threads(1);random.seed(SEED);np.random.seed(SEED);torch.manual_seed(SEED);start=time.monotonic()
 def guard():require(time.monotonic()-start<1800 and resource.getrusage(resource.RUSAGE_SELF).ru_maxrss<=2936012 and rn.ar.available()>=1572864,'bounded disposable native read owner')
 core=Flat(root=a.assets.resolve(),workers=1,cpu_threads=1,seed=SEED,cortical_shape=(4,256),speech_representation='coincidence',collect_telemetry=False)
 try:
  ids=list(range(50257));core.spiking_language_loop.ensure_tokens(ids);nr.check_vocab(core,ids)
  ss=sp.sources('A');rows=rn.freeze(core,ss);atlas,fit=pre.make_atlas('A',seed=SEED);evalrs=[r for r in rows if r['split']=='heldout'or r['template']==0];require(len(evalrs)==16,'fixed 8 train/8 held source pairs')
  owner0=nr.digest(core);w0=nr.data_sha256(core.spiking_language_loop.w_projector)
  with a.out.open('x')as file:
   def emit(r):file.write(json.dumps(r,separators=(',',':'),allow_nan=False,sort_keys=True)+'\n');file.flush()
   emit(dict(stage='start',seed=SEED,runtime=rn.ar.RUNTIME,arms=ARMS,cases=rows,fit=fit,owner=owner0,W=w0,pins=pins,eval_inventory=[r['key']for r in evalrs]))
   train=sp.schedule(rows,1);t=rn.train_wave(core,Flat,train,Pair,1,'stock',atlas,ss,emit,nr,guard);require(t['physical_ticks']==320,'single stock training wave')
   pin=nr.digest(core);w=nr.data_sha256(core.spiking_language_loop.w_projector);tick=int(core.chemistry.tick);require(tick==320,'native stock acquired state')
   # Use identical trained owner, every read restores exact W+runtime+tick.
   rn.na=post
   emit(dict(stage='trained_state',owner=pin,W=w,tick=tick,router=receipt(core.moe_cortex.w_router),theta=receipt(core.moe_cortex.homeostatic_expert_theta)))
   for arm in ARMS:
    guard();mode='stock'if arm=='stock'else 'post_sham'if arm.endswith('sham')else 'post_adaptive';log=lambda r:emit(dict(r,arm=arm))
    with candidate(core,arm):obs=rn.panel(core,evalrs,ids,nr,observe,GenerationCase,score_raw,'acute',mode,atlas,ss,log,guard)
    require(nr.digest(core)==pin and nr.data_sha256(core.spiking_language_loop.w_projector)==w and core.chemistry.tick==tick,'same once-trained owner exact restore after arm')
    log(dict(stage='arm_terminal',summary=rn.summary(obs),owner=pin,W=w,tick=tick))
   emit(dict(stage='terminal',status='COMPLETE',train_ticks=320,arms=ARMS,owner=pin,W=w,wall=time.monotonic()-start,release_permitted=False))
 finally:core.close()
if __name__=='__main__':main()
