"""Native exact existing SHA batched scalar benchmark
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
from experiments.knowledge_core_unification.yellow.y532.fast_digest import fast_sha256
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
def main():
 p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();seed=28245;torch.set_num_threads(1);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
 for n,pin in ASSETS.items():assert sha256((a.assets/'data/gpt2'/n).read_bytes()).hexdigest()==pin
 core=Flat(a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False);d=dict(seed=seed,status='running',committed_ticks=0,preview_ticks=0,rows=[])
 def save():a.out.write_text(json.dumps(d,separators=(',',':'),allow_nan=False))
 try:
  freeze(core);core.spiking_language_loop.ensure_tokens(list(range(50257)));warm(core,PROMPTS[0]);d['committed_ticks']=8;x=core.compute_stimulus_vec64(core.encode_text(PROMPTS[0]));save()
  for i in range(3):
   before=core.export_runtime_state(reuse_tensors=True,versions={});t=time.perf_counter();sha=data_sha256(before);before_reference_s=time.perf_counter()-t;t=time.perf_counter();fast=fast_sha256(before);before_fast_s=time.perf_counter()-t;assert sha==fast;del before
   life=core.life;snap=life.export_tick_snapshot(core);st=clocks(core);rp=rng_pin();life.tick(core,x,hippocampal_learning_override=False);d['preview_ticks']+=1
   changed=fast_sha256(core.export_runtime_state(reuse_tensors=True,versions={}));assert changed!=sha
   life.restore_tick_snapshot(core,snap);assert clocks(core)==st and rng_pin()==rp
   after=core.export_runtime_state(reuse_tensors=True,versions={});t=time.perf_counter();actual_sha=data_sha256(after);reference_s=time.perf_counter()-t;t=time.perf_counter();actual_fast=fast_sha256(after);fast_s=time.perf_counter()-t
   d['rows'].append(dict(index=i,before_sha=sha,before_fast=fast,changed_sha=changed,restored_sha=actual_sha,restored_fast=actual_fast,before_reference_s=before_reference_s,before_fast_s=before_fast_s,reference_s=reference_s,fast_s=fast_s));save();assert sha==actual_sha==actual_fast,'exact native rollback or SHA parity mismatch'
   del after,snap;gc.collect()
  d['status']='complete';save();print(d['committed_ticks'],d['preview_ticks'],[(r['before_reference_s'],r['before_fast_s'],r['reference_s'],r['fast_s']) for r in d['rows']],flush=True)
 except BaseException as ex:d.update(status='failed',error=type(ex).__name__+': '+str(ex));save();raise
 finally:core.close()
if __name__=='__main__':main()
