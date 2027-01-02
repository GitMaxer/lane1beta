"""Independent native acquisition and detached timestamp-only digest comparison."""
import argparse,dataclasses,json,random
from pathlib import Path
import numpy as np,torch
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat,ExternalEvaluationBackupCache
from ziwago.organism.trainer_handoff import data_sha256 as sha,runtime_source_sha256
from ziwago.app.data import TokenizedDialogPair
from tools.probes.native_full_vocab_retention import Case,free,check_vocab,digest
p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--replicate',choices=('a','b'),required=True);a=p.parse_args();seed=2311
torch.set_num_threads(1);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
def emit(x):print(json.dumps(x,allow_nan=False),flush=True)
c=Flat(root=a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(4,256),speech_representation='coincidence',collect_telemetry=False);ids=list(range(50257));l=c.spiking_language_loop;l.ensure_tokens(ids);check_vocab(c,ids)
cases=[]
for j,(word,color)in enumerate((('fern','green'),('moss','blue'))):
 target=c.encode_text(color);assert len(target)==1
 for split,prompt in [('train',f'The label is {word}. Report its code.'),('heldout',f'I see {word}. What is its code?')]:
  cases.append(Case(f'{split}-{j}','A',split,split,prompt,target[0],color,split,j,0))

def receipt(label):
 # Detach/copy only the provenance dict. Large native tensors remain read-only aliases during hash computation.
 state=c.export_runtime_state(reuse_tensors=True,versions={});raw=sha(state);assert raw==digest(c)
 core=state['core'];records=core['language_memory_records'];assert isinstance(records,list)
 original=[r.get('observed_at')for r in records];assert all(isinstance(t,str)and t for t in original)
 normalized_records=[dict(r,observed_at='DIAGNOSTIC_TIMESTAMP_SENTINEL')for r in records]
 normalized_core=dict(core,language_memory_records=normalized_records);normalized=dict(state,core=normalized_core)
 restored=dict(normalized,core=dict(normalized_core,language_memory_records=[dict(r,observed_at=t)for r,t in zip(normalized_records,original)]))
 assert sha(restored)==raw and digest(c)==raw
 emit({'stage':'digest_receipt','label':label,'raw':raw,'canonical_timestamp_only':sha(normalized),'raw_core_fields':{k:sha(v)for k,v in core.items()},'canonical_core_fields':{k:sha(v)for k,v in normalized_core.items()},'raw_root_fields':{k:sha(v)for k,v in state.items()},'canonical_root_fields':{k:sha(v)for k,v in normalized.items()},'observed_at':original,'provenance_pairs':[r['pair_id']for r in records],'W':sha(l.w_projector),'bank':sha((c.dendritic_plateau_readout.w_ca3_attractors,c.dendritic_plateau_readout.w_ca3_sdr)),'clock':int(c.chemistry.tick),'detached_reverse_verified':True,'live_raw_unchanged':True})
try:
 emit({'stage':'start','runtime':runtime_source_sha256(),'torch':torch.__version__,'replicate':a.replicate,'seed':seed,'cases':[dataclasses.asdict(z)|{'ids':c.encode_text(z.prompt)}for z in cases]});receipt('initial')
 train=[z for z in cases if z.split=='train'];schedule=train+train[::-1];pairs=[TokenizedDialogPair('ask_to_test_provenance',c.encode_text(z.prompt),[z.target],1.,split='train')for z in schedule]
 b=int(c.chemistry.tick);c.life.cfg.language_full_window=True
 try:r=c.train_wave_with_neuromodulator_reward(pairs,wave_idx=1,training_modules=('spiking','dendritic','hippocampus'),query_preparation_mode='consistent',mesh_recovery_extra_windows=0)
 finally:c.life.cfg.language_full_window=False
 emit({'stage':'train','schedule':[z.key for z in schedule],'ticks':int(c.chemistry.tick)-b,'updates':r.get('spiking_token_updates')});receipt('after_train')
 pin=digest(c)
 with ExternalEvaluationBackupCache() as cache:
  for z in cases:
   assert digest(c)==pin;rr=free(c,z,ids,cache,recovery=1,release=True,max_tokens=3);assert digest(c)==pin;emit({'stage':'free','case':z.key,'row':rr})
 assert digest(c)==pin;emit({'stage':'summary','status':'complete','owner_restore_exact':True})
finally:c.close()
