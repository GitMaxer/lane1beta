"""Actual public BPE native full-vocab framed checkpoint across independently constructed Python processes."""
import argparse,copy,hashlib,json,random,shutil,tempfile,time
from pathlib import Path
import numpy as np
import torch
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14
from ziwago.app.data import TokenizedDialogPair
from ziwago.research.cam_train_transport import training_transport_trial
from ziwago.research.cam_context_transport import ContextTransport
from ziwago.research.cam_episode_chronology import episode_chronology_trial
from ziwago.research.cam_yoked_training import training_manifest
from ziwago.research.cam_checkpoint_frames import unpack_checkpoint_payload
from ziwago.organism.trainer_handoff import data_sha256,runtime_source_sha256
from ziwago.evaluation.native_generation_probe import GenerationCase,run_native_generation_probe
from tools.probes.cam_native_phase29 import exercise
SOURCE='f91d9825f17b2be2e9a99406c0bb38a29b64ad4b'
MODULES=['spiking','dendritic','hippocampus'];MODE='consistent'
TRAIN=(('A red mug stands nearby. What color is the mug?','red'),('A green book stands nearby. What color is the book?','green'),
 ('The red scarf is on a table. Name the color.','red'),('The green lamp is on a table. Name the color.','green'),
 ('A yellow ribbon lies nearby. What color is it?','yellow'),('A blue kite lies nearby. What color is it?','blue'),
 ('The yellow coat hangs here. Name its color.','yellow'),('The blue bowl rests here. Name its color.','blue'))
FREE=(GenerationCase('hold1','hold1','A green cup rests on the table. Name its color.',('green',)),
 GenerationCase('hold2','hold2','A red kite sits by a window. What color is it?',('red',)),
 GenerationCase('hold3','hold3','A yellow scarf lies on the floor. Name its color.',('yellow',)),
 GenerationCase('hold4','hold4','A blue lamp hangs nearby. What color is it?',('blue',)))
ASSETS={'vocab.json':'196139668be63f3b5d6574427317ae82f612a97c5d1cdaf36ed2256dbf636783','merges.txt':'1ce1664773c50f3e0cc8842619a93edc4624525b728b188a9e0be33b7726adc5'}
def emit(r):print(json.dumps(r,allow_nan=False),flush=True)
def file_sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1024**2),b''):h.update(b)
 return h.hexdigest()
def build(assets,root,seed,full):
 d=root/'data/gpt2';d.mkdir(parents=True)
 for name,sha in ASSETS.items():assert file_sha(assets/name)==sha;shutil.copyfile(assets/name,d/name)
 random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.set_num_threads(1)
 c=ZiwagoPureSynapticDialogueOrganismV14(root=root,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
 if full:c.spiking_language_loop.ensure_tokens(list(range(50257)))
 else:
  words='red green yellow blue yes no cat dog stone water'
  ids=sorted(set(range(256))|{i for word in words.split() for i in c.encode_text(word)}|{c.eos_token_id})
  c.spiking_language_loop.ensure_tokens(ids)
 c.dialogue_writes_enabled=False;c.online_learning_enabled=False
 cfg=copy.deepcopy(c.life.cfg);cfg.language_full_window=True;cfg.ticks_per_token=3;c.enable_integrated_organism(cfg)
 c._neuromod_reference=dict(c._raw_neuromod_gains())
 return c
def normalized(c):
 s=c.export_runtime_state();s['core'].pop('loaded_checkpoint_path',None);return data_sha256(s)
def components(c):
 h=c.life.hippo.episodic;l=c.spiking_language_loop
 return {'runtime_sha':normalized(c),'W_sha':data_sha256(l.w_projector),'E_sha':data_sha256(l.mesh_vector_encoder),'T_sha':data_sha256(l.temporal_encoder),'episode_sha':data_sha256(h.episodes),'sequence_sha':data_sha256(h.w_ca3_seq),'episode_count':len(h.episodes),'clock':int(c.chemistry.tick),'vocab':len(l.token_ids)}
def create(c,d):
 pairs=[TokenizedDialogPair('fresh_public_bpe',c.encode_text(q),c.encode_text(a),2.5,split='train')for q,a in TRAIN]
 declarations=tuple((f'fresh-trajectory-{i//4}',i%4)for i in range(len(pairs)))
 anchored=data_sha256(c.export_runtime_state());source=runtime_source_sha256();manifest=training_manifest(pairs,MODULES,1,MODE);start=int(c.chemistry.tick)
 with training_transport_trial(c,policy=ContextTransport(),query_mode=MODE,train_pairs=pairs,training_sha256=manifest,anchor_sha256=anchored,source_sha256=source,disposable=True),episode_chronology_trial(c,train_pairs=pairs,declarations=declarations,training_sha256=manifest,anchor_sha256=anchored,source_sha256=source,disposable=True)as chrono:
  trained=c.train_wave_with_neuromodulator_reward(pairs,wave_idx=1,training_modules=MODULES,query_preparation_mode=MODE)
 owner=components(c);emit({'stage':'trained','physical_ticks':int(c.chemistry.tick)-start,'native_updates':trained['spiking_token_updates'],'actual_owner':owner,'chronology':chrono})
 assert owner['episode_count']==len(pairs)
 anchor=c.export_runtime_state()
 fileinfo={}
 for mode,path in [('ordinary',d/'native.pt'),('framed',d/'frames.pt')]:
  c.load_runtime_state(anchor,remove_missing_attributes=True);assert components(c)==owner
  t=time.perf_counter();v=c.save_self_contained_checkpoint(path,episode_frames=(mode=='framed'))
  fileinfo[mode]={'sha256':file_sha(path),'bytes':path.stat().st_size,'save_seconds':time.perf_counter()-t,'validation':v}
  emit({'stage':'saved','mode':mode,**fileinfo[mode],'normalized_owner':components(c)})
  assert components(c)==owner
 del anchor
 dense=torch.load(d/'native.pt',map_location='cpu',weights_only=True);env=torch.load(d/'frames.pt',map_location='cpu',weights_only=True);rebuilt=unpack_checkpoint_payload(env)
 sha=data_sha256(dense);assert sha==data_sha256(rebuilt)
 emit({'stage':'exact_file_logical','logical_sha':sha,'frame_bytes':sum(len(f)for f in env['frames']),'episode_sha':env['episode_sha256'],'files':fileinfo})
 (d/'manifest.json').write_text(json.dumps({'owner':owner,'files':fileinfo,'logical_sha':sha}))
def receiver(c,d,mode):
 ref=json.loads((d/'manifest.json').read_text());before=components(c);expected=ref['owner'];assert before['runtime_sha']!=expected['runtime_sha']
 p=d/('native.pt'if mode=='ordinary'else'frames.pt')
 assert file_sha(p)==ref['files'][mode]['sha256']
 t=time.perf_counter()
 try:
  result=c.load_self_contained_checkpoint(p,**({'allow_episode_frames':True,'trusted_sha256':ref['files'][mode]['sha256']}if mode=='framed'else{}))
 except Exception as e:
  emit({'stage':'load_refused','mode':mode,'exception_class':type(e).__name__,'reason':str(e),'owner_exact_rollback':components(c)==before});raise
 restored=components(c);emit({'stage':'loaded','mode':mode,'initial_receiver':before,'restored':restored,'original':expected,'load_seconds':time.perf_counter()-t,'validation':result})
 # Source path metadata normalized. Exact components and measured subsequent behavior are separate.
 before_eval=components(c)
 free=run_native_generation_probe(c,FREE,max_tokens=3,max_physical_ticks=256,max_seconds=90.,detailed_delivery=True,query_preparation_mode='consistent')
 assert free['observed_rollout_receipts_verified'] and components(c)==before_eval
 free.pop('seconds',None)
 emit({'stage':'actual_free','mode':mode,'native_free':free,'owner_exact_rollback':True})
 out=exercise(c);emit({'stage':'actual_graph_physical_swr','mode':mode,'native':out,'final':components(c)})
def main():
 p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--data',type=Path,required=True);p.add_argument('--mode',choices=('create','ordinary','framed'),required=True);p.add_argument('--seed',type=int,required=True);p.add_argument('--full-vocab',action='store_true');a=p.parse_args()
 emit({'stage':'process_start','source_commit':SOURCE,'runtime_source_sha':runtime_source_sha256(),'mode':a.mode,'seed':a.seed,'full_vocab':a.full_vocab})
 with tempfile.TemporaryDirectory(prefix='public_bpe_checkpoint_')as temp:
  c=build(a.assets,Path(temp),a.seed,a.full_vocab)
  try:
   if a.mode=='create':create(c,a.data)
   else:receiver(c,a.data,a.mode)
   emit({'stage':'process_done','mode':a.mode})
  finally:c.close()
if __name__=='__main__':main()
