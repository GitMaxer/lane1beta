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
 # The actual _language_apical_memory_stamp source stores process-local id(tensor), data_ptr and _version.
 # Only the two pointer fields are canonicalized in a detached data snapshot. Preserve all cache decision content, version, shape and dtype.
 cache=core.get('_apical_episode_cache');pointer_receipt=[];fixed_cache=cache
 if isinstance(cache,dict) and 'memory_stamp'in cache:
  stamp=cache['memory_stamp'];assert stamp['__sequence__']=='tuple';items=[]
  for item in stamp['items']:
   assert item['__sequence__']=='tuple';vv=list(item['items']);assert len(vv)in(2,6)
   if len(vv)==6:
    assert type(vv[1])is int and type(vv[2])is int and type(vv[5])is int
    pointer_receipt.append({'name':vv[0],'raw_pointer_pair_sha':sha((vv[1],vv[2])),'shape':vv[3],'dtype':vv[4],'version':vv[5]})
    vv[1]=0;vv[2]=0
   items.append(dict(item,items=vv))
  fixed_stamp=dict(stamp,items=items);fixed_cache=dict(cache,memory_stamp=fixed_stamp)
 fixed_core=dict(normalized_core)
 if '_apical_episode_cache'in core:fixed_core['_apical_episode_cache']=fixed_cache
 fixed=dict(state,core=fixed_core)
 restore_core=dict(fixed_core,language_memory_records=records)
 if '_apical_episode_cache'in core:restore_core['_apical_episode_cache']=cache
 assert sha(dict(state,core=restore_core))==raw and digest(c)==raw
 emit({'stage':'digest_receipt','label':label,'raw':raw,'canonical_timestamp_only':sha(normalized),'canonical_timestamp_pointer':sha(fixed),'raw_core_fields':{k:sha(v)for k,v in core.items()},'canonical_core_fields':{k:sha(v)for k,v in fixed_core.items()},'raw_root_fields':{k:sha(v)for k,v in state.items()},'canonical_root_fields':{k:sha(v)for k,v in fixed.items()},'observed_at':original,'provenance_pairs':[r['pair_id']for r in records],'cache_pointer_receipts':pointer_receipt,'cache_content_sha':sha({k:v for k,v in cache.items()if k!='memory_stamp'})if isinstance(cache,dict)else None,'W':sha(l.w_projector),'bank':sha((c.dendritic_plateau_readout.w_ca3_attractors,c.dendritic_plateau_readout.w_ca3_sdr)),'clock':int(c.chemistry.tick),'detached_reverse_verified':True,'live_raw_unchanged':True})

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
