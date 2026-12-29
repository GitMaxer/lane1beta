"""Separate exposed-seed acquisition-stage diagnostic. Not an independent holdout."""
import argparse,inspect,json,textwrap,time,types,traceback,hashlib,random
import numpy as np
from pathlib import Path
import torch
import ziwago.cortex.spiking_language as sl
from ziwago.organism.trainer_handoff import runtime_source_sha256
from probe import clock,sha,PIN
from drift_run import state
from independent_run import CORPUS,MODES,Gate,fresh_base
import frequency_credit as fc

def acquisition(a):
 mode,seed=a.mode,a.seed
 prior=[]
 if mode in ('count_matched','norm_matched'):
  prior=[json.loads((a.dir/f'acquisition_{seed}_{m}.json').read_text())['result'] for m in ('stock','content_only')]
 gate=Gate(mode,*prior);native_setup=fc.setup;capture={}
 def setup_hook(a,seed):
  o,c=native_setup(a,seed);l=c.spiking_language_loop;old=l._learn_token
  initial=state(c);nr=np.random.get_state()
  initial['python_rng_sha']=hashlib.sha256(repr(random.getstate()).encode()).hexdigest()
  initial['numpy_rng_sha']=hashlib.sha256(nr[1].tobytes()+repr((nr[0],*nr[2:])).encode()).hexdigest()
  initial['torch_cpu_rng_sha']=sha(torch.random.get_rng_state())
  capture.update(o=o,c=c,l=l,old=old,initial=initial,encoder_start=l.mesh_vector_encoder.detach().clone())
  def project(U,onset,target,alpha):return gate.project(U,bool(onset),int(target),int(c.eos_token_id),float(alpha),clock(c))
  def measure(before,after):return gate.measure(before,after,clock(c))
  f=old.__func__;s=textwrap.dedent(inspect.getsource(f))
  needle='mesh_vector_encoder_update = mesh_vector_encoder_update / float(self.temporal_bins)';assert s.count(needle)==1
  indent=next(v for v in s.splitlines() if needle in v).split(needle)[0]
  s=s.replace(needle,needle+'\n'+indent+'if not freeze_representation:mesh_vector_encoder_update=acquire_project(mesh_vector_encoder_update,cortical_out.language_onset,target_token,self.learning_rate*0.1*mod)')
  needle='mesh_vector_encoder_applied_delta_norm = float(';assert s.count(needle)==1
  indent=next(v for v in s.splitlines() if needle in v).split(needle)[0]
  s=s.replace(needle,'acquire_measure(mesh_vector_encoder_before,self.mesh_vector_encoder)\n'+indent+needle)
  ns=dict(f.__globals__,acquire_project=project,acquire_measure=measure);ns['_update_projector']=lambda *args,**kw:sl._update_projector(*args,**kw)
  exec(compile(s,'<acquisition-one-native-writer>','exec'),ns);patched=ns[f.__name__];capture['native_credit']=[]
  def verified_learn(self,cortical_out,target_token,*args,**kwargs):
   r=patched(self,cortical_out,target_token,*args,**kwargs)
   if r.get('loss_status')=='scored':capture['native_credit'].append(dict(tick=clock(c),target=int(target_token),onset=bool(cortical_out.language_onset),W_actual_delta=r.get('readout_applied_delta_norm'),mesh_actual_delta=r.get('mesh_vector_encoder_applied_delta_norm'),temporal_actual_delta=r.get('temporal_encoder_applied_delta_norm'),mesh_synaptic_delta=r.get('mesh_update_norm')))
   return r
  l._learn_token=types.MethodType(verified_learn,l)
  return o,c
 fc.setup=setup_hook
 try:o,c,base=fresh_base(a,seed,True,True)
 finally:
  fc.setup=native_setup
  if capture:capture['l']._learn_token=capture['old']
 assert len(gate.rec)==len(gate.actual)==len(base['updates'])==base['sll'],(len(gate.rec),len(gate.actual),len(base['updates']),base['sll'])
 assert len(capture['native_credit'])==len(gate.actual)
 for x,y,z,n in zip(gate.rec,gate.actual,base['updates'],capture['native_credit']):
  assert x['tick']==y['tick']==z['tick']==n['tick'] and x['target']==z['target']==n['target'] and x['onset']==(z['position']==0)==n['onset']
  assert abs(y['actual_delta_norm']-n['mesh_actual_delta'])<1e-7
 post=state(c);qual=all(q['complete'] for q in base['free'])
 # Stock baseline should replay prior same-seed initial acquisition exactly.
 # Compare raw base receipts from completed registered pilot, not old 192-194.
 if mode=='stock':
  p=a.pilot_raw/f'fresh_{seed}_stock.json'
  assert p.exists()
  baseline=json.loads(p.read_text())['result']['base']
  assert json.loads(json.dumps(base,ensure_ascii=False,allow_nan=False))==baseline,"stock acquisition replay differs"
 return dict(seed=seed,mode=mode,qualified=qual,initial=capture['initial'],post=post,base=base,actual_matrix_delta=float((c.spiking_language_loop.mesh_vector_encoder-capture['encoder_start']).norm()),training=dict(encoder_directions=gate.rec,encoder_applied=gate.actual,native_credit=capture['native_credit'],budget=gate.budget()),physical_ticks=base['physical_ticks'],SLL=base['sll'])

def main():
 p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--dir',type=Path,required=True);p.add_argument('--pilot-raw',type=Path,required=True);p.add_argument('--seed',type=int,choices=(301,302),required=True);p.add_argument('--mode',choices=MODES,required=True);a=p.parse_args()
 torch.set_num_threads(1);torch.set_num_interop_threads(1);start=time.monotonic();a.assets=a.assets.resolve();a.dir=a.dir.resolve();a.pilot_raw=a.pilot_raw.resolve()
 # Guard against overlapping this diagnostic with incomplete primary 24-arm record.
 assert all((a.pilot_raw/f'fresh_{seed}_{mode}.json').exists() or (a.pilot_raw/f'failed_{seed}_{mode}.txt').exists() for seed in CORPUS for mode in MODES),"main pilot record incomplete"
 try:r=acquisition(a)
 except Exception:
  (a.dir/f'failed_{a.seed}_{a.mode}.txt').write_text(traceback.format_exc());raise
 doc=dict(source=PIN,runtime_source_sha256=runtime_source_sha256(),torch_version=torch.__version__,elapsed_seconds=time.monotonic()-start,result=r)
 f=a.dir/f'acquisition_{a.seed}_{a.mode}.json';f.write_text(json.dumps(doc,ensure_ascii=False,allow_nan=False,separators=(',',':'))+'\n')
 print('FINISHED',a.seed,a.mode,r['qualified'],r['physical_ticks'],r['SLL'],r['training']['budget'],hashlib.sha256(f.read_bytes()).hexdigest(),flush=True)
if __name__=='__main__':main()
