"""Full native real ZoneEventFrame -> NOT_ACCEPTED SLTT candidate plumbing.
No deployment; synthetic public text labels fixed prior to capture, no production weights."""
import argparse,copy,hashlib,json,random,time,statistics
from pathlib import Path
import numpy as np
import torch
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14
from ziwago.cortex.native_sltt_bridge import frames_to_sltt_tensors,fit_sltt_from_native_frames
from ziwago.cortex.sltt_mesh_trainer import SLTTFullMeshTrainer
from ziwago.organism.trainer_handoff import data_sha256
p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--device',choices=['cpu','cuda'],default='cuda');p.add_argument('--seed',type=int,default=71);p.add_argument('--zones',type=int,default=16);p.add_argument('--width',type=int,default=1024);a=p.parse_args();torch.set_num_threads(2);torch.manual_seed(a.seed);np.random.seed(a.seed);random.seed(a.seed)
if a.device=='cuda':torch.cuda.manual_seed_all(a.seed);torch.cuda.set_per_process_memory_fraction(.60)
torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
c=ZiwagoPureSynapticDialogueOrganismV14(root=a.assets,workers=1,cpu_threads=2,seed=a.seed,cortical_shape=(a.zones,a.width),speech_representation='coincidence',collect_telemetry=False);c.to(a.device)
labels=[c.encode_text('red')[0],c.encode_text('blue')[0],c.eos_token_id];loop=c.spiking_language_loop;loop.ensure_tokens(labels);c.learning_enabled=False;c.life.learning_enabled=False;loop.learning_enabled=False;c.online_learning_enabled=False;c.dialogue_writes_enabled=False
prompts=[('The lantern is red.',0),('The cup is blue.',1),('The book is red.',0),('The bridge is blue.',1),('The stone is red.',0),('The leaf is blue.',1),('The bell is red.',0),('The boat is blue.',1)]
frames=[];targets=[]
with torch.no_grad():
 for prompt,label in prompts:
  raw=c.compute_stimulus_vec64(c.encode_text(prompt));out=c.life.present(c,raw,plastic_override=False,hippocampal_learning_override=False)
  assert len(out.zone_event_frames)==4
  for f in out.zone_event_frames:
   assert f.chemistry is not None and 'ach' in f.chemistry.global_state and f.prediction_error_by_zone is not None
   frames.append(copy.deepcopy(f));targets.append(label)
assert len(frames)==32
mesh=c.moe_cortex.synaptic_mesh;before_sha=data_sha256((mesh.zone_connection_weights,mesh.recurrent_connection_weights,loop.w_projector));frame_sha=data_sha256([(f.tick_id,f.spikes_by_zone,f.zone_weights,f.chemistry.global_state['ach'],f.prediction_error_by_zone) for f in frames]);tgt=torch.tensor(targets,dtype=torch.long,device=a.device).reshape(-1,1)
trainer=SLTTFullMeshTrainer(mesh,loop,logit_scale=8.0).to(a.device);packed=frames_to_sltt_tensors(frames,n_zones=a.zones,n_population=a.width,device=a.device)
assert packed['provenance']=='exact_native_zone_event_frames'
def replay_loss():
 state=packed['spikes_seq'].new_zeros((1,a.width));vals=[]
 with torch.no_grad():
  for i in range(len(frames)):
   logits,state=trainer.step_sltt(packed['spikes_seq'][i],packed['zone_weights_seq'][i],state,ach=packed['ach_seq'][i],pe_mean=packed['pe_mean_seq'][i]);vals.append(float(torch.nn.functional.cross_entropy(logits,tgt[i])))
 return vals
loss_before=replay_loss()
if a.device=='cuda':torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
t=time.perf_counter();result=fit_sltt_from_native_frames(trainer,frames,tgt,lr=.05,device=a.device)
if a.device=='cuda':torch.cuda.synchronize()
elapsed=time.perf_counter()-t;loss_after=replay_loss();cand=result['candidates'];zw=cand['mesh']['zone_connection_weights'];rw=cand['mesh']['recurrent_connection_weights'];row_error=max(float((zw.sum(-1)-1).abs().max()),float((rw.sum(-1)-1).abs().max()));after_sha=data_sha256((mesh.zone_connection_weights,mesh.recurrent_connection_weights,loop.w_projector));after_frame_sha=data_sha256([(f.tick_id,f.spikes_by_zone,f.zone_weights,f.chemistry.global_state['ach'],f.prediction_error_by_zone) for f in frames]);assert before_sha==after_sha and frame_sha==after_frame_sha
print(json.dumps({'source_sha':'d4305c982996e4096a197464ba3b6b5c457e6ae5','device':a.device,'seed':a.seed,'shape':[a.zones,a.width],'frames':len(frames),'frame_sha':frame_sha,'tick_ids':list(result['tick_ids']),'real_ach':list(result['ach_seq']),'real_pe_mean':list(result['pe_mean_seq']),'target_columns':targets,'labels':labels,'status':result['status'],'provenance':result['provenance'],'metrics':result['metrics'],'fixed_sequence_loss_before':loss_before,'fixed_sequence_loss_after':loss_after,'mean_loss_before':statistics.mean(loss_before),'mean_loss_after':statistics.mean(loss_after),'finite':bool(np.isfinite(loss_before+loss_after).all()),'simplex_max_abs_error':row_error,'simplex_atol_1e5':row_error<=1e-5,'native_W_weights_unchanged':True,'frames_unchanged':True,'peak_cuda_allocated_mib':torch.cuda.max_memory_allocated()/2**20 if a.device=='cuda' else None,'wall_ms_per_step':elapsed*1e3/len(frames),'limits':'same-sequence surrogate candidate evaluation, predetermined synthetic text target labels per native window, no heldout/generation or G3 claim, no model deployment'}));c.close()
