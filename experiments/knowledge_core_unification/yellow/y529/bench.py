"""Actual native compiled immutable reference fused SHA / exact full logical scan
benchmark. Two independent complete digest comparisons as reference.
No bypass of actual exact-state authority, no carrier or model training.
"""
import argparse,json,random,time,gc
from pathlib import Path
from hashlib import sha256
import numpy as np
import torch
from experiments.knowledge_core_unification.hmce.vsa2_projector.role_orientation import ASSETS
from experiments.knowledge_core_unification.yellow.y508.capture import warm,freeze,PROMPTS
from experiments.knowledge_core_unification.yellow.y434.calibration import clocks,rng_pin
from experiments.knowledge_core_unification.yellow.y529.compiled import compile,compare
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
def main():
 p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();seed=28243;torch.set_num_threads(1);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
 for n,pin in ASSETS.items():assert sha256((a.assets/'data/gpt2'/n).read_bytes()).hexdigest()==pin
 core=Flat(a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False);d=dict(seed=seed,status='running',committed_ticks=0,preview_ticks=0,rows=[])
 def save():a.out.write_text(json.dumps(d,separators=(',',':'),allow_nan=False))
 try:
  freeze(core);core.spiking_language_loop.ensure_tokens(list(range(50257)));warm(core,PROMPTS[0]);d['committed_ticks']=8;x=core.compute_stimulus_vec64(core.encode_text(PROMPTS[0]));save()
  for i in range(3):
   t=time.perf_counter();before=core.export_runtime_state(reuse_tensors=True,versions={});export_s=time.perf_counter()-t;t=time.perf_counter();ref=compile(before);compile_s=time.perf_counter()-t;t=time.perf_counter();sha=data_sha256(before);before_hash_s=time.perf_counter()-t;assert ref.sha==sha;del before;life=core.life;snap=life.export_tick_snapshot(core);st=clocks(core);rp=rng_pin()
   life.tick(core,x,hippocampal_learning_override=False);d['preview_ticks']+=1
   changed=compare(ref,core.export_runtime_state(reuse_tensors=True,versions={}));assert not changed['equal']
   life.restore_tick_snapshot(core,snap);assert clocks(core)==st and rng_pin()==rp
   t=time.perf_counter();after=core.export_runtime_state(reuse_tensors=True,versions={});current_export_s=time.perf_counter()-t
   t=time.perf_counter();equal=compare(ref,after);compare_s=time.perf_counter()-t;t=time.perf_counter();actual_sha=data_sha256(after);hash_s=time.perf_counter()-t
   d['rows'].append(dict(index=i,before_sha=sha,restored_sha=actual_sha,result=equal,changed=changed,export_s=export_s,compile_s=compile_s,reference_bytes=ref.bytes,reference_tensors=ref.tensors,before_hash_s=before_hash_s,current_export_s=current_export_s,compare_s=compare_s,hash_s=hash_s));save();assert equal['equal'] and sha==actual_sha,'exact detached tree comparison or native rollback mismatch'
   del ref,after,snap;gc.collect()
  d['status']='complete';save();print(d['committed_ticks'],d['preview_ticks'],[(r['compile_s'],r['compare_s'],r['hash_s']) for r in d['rows']],flush=True)
 except BaseException as ex:d.update(status='failed',error=type(ex).__name__+': '+str(ex));save();raise
 finally:core.close()
if __name__=='__main__':main()
