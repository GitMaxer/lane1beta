"""One-host CPU/T4 selection, same actual CPU initialized owner transported
to CUDA, fixed PV tie rule control. Real public BPE native greedy generation,
untrained W (not an accuracy benchmark). Fully bounded, no forced selections.
"""
import argparse,contextlib,hashlib,inspect,json,random,statistics,textwrap,time
from pathlib import Path
import numpy as np
import torch
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14,ExternalEvaluationBackupCache
from ziwago.organism.trainer_handoff import data_sha256
p=argparse.ArgumentParser()
p.add_argument('--assets',type=Path,required=True)
p.add_argument('--inventory',choices=['3','17','full'],required=True)
p.add_argument('--seed',type=int,default=173)
p.add_argument('--zones',type=int,default=4)
p.add_argument('--width',type=int,default=256)
p.add_argument('--device',choices=['both','cpu'],default='both')
a=p.parse_args()
torch.set_num_threads(2);random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed)
if a.device=='both':
 assert torch.cuda.is_available();torch.cuda.manual_seed_all(a.seed);torch.cuda.set_per_process_memory_fraction(.60)
torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
def emit(x):print(json.dumps(x,ensure_ascii=False,allow_nan=False),flush=True)
def digest(c):return data_sha256(c.export_runtime_state(reuse_tensors=True,versions={}))
c=ZiwagoPureSynapticDialogueOrganismV14(root=a.assets,workers=1,cpu_threads=2,seed=a.seed,cortical_shape=(a.zones,a.width),speech_representation='coincidence',collect_telemetry=False)
loop=c.spiking_language_loop
words=('red','blue','green','yellow','orange','purple','white','black','brown','gray','cat','dog','bird','fish','horse','tree')
ids=[c.encode_text(w) for w in words];assert all(len(x)==1 for x in ids) and len({x[0] for x in ids})==16
eos=int(c.eos_token_id);n_vocab=c.vsa_encoder.vocab_size
labels=([x[0] for x in ids[:2]]+[eos]) if a.inventory=='3' else ([x[0] for x in ids]+[eos]) if a.inventory=='17' else list(range(n_vocab))
loop.ensure_tokens(labels);assert list(loop.token_ids)==labels
c.learning_enabled=False;c.life.learning_enabled=False;loop.learning_enabled=False;c.online_learning_enabled=False;c.dialogue_writes_enabled=False;c.external_online_learning_allowed=False
for col in c.moe_cortex.columns:col.pyr.cfg.stochastic=False
prompts=['The cloth is red. Which color is it?','The cup is blue and the lantern is red. What color is the lantern?','A small bird rests on a branch. Name the animal.']
for prompt in prompts:c.encode_text(prompt)
# Logical tensor fingerprint includes shape/dtype/bytes, independent of
# device. Hash every named local synapse reservoir, mask and projector,
# plus entire exported state (no claim of equality if device/RNG differs).
def weights():
 return {'projector':data_sha256(loop.w_projector),'synapses':data_sha256([[(getattr(col,k).w_slow,getattr(col,k).w_fast,getattr(col,k).mask) for k in ('w_ff','w_rec','w_fb')] for col in c.moe_cortex.columns]),'projector_dtype':str(loop.w_projector.dtype)}
CPUw=weights();anchor=digest(c)
cls=type(c.moe_cortex.columns[0]);original=cls.step
src=textwrap.dedent(inspect.getsource(original));needle='topk_indices = pyr_s.topk(k, dim=1).indices';assert src.count(needle)==1
# Exact stable sorting on both devices, no different PV gain or tie random.
name='_ask_test_stable_pv_step';g=original.__globals__;assert name not in g
try:
 exec(compile(src.replace(needle,'topk_indices = torch.argsort(pyr_s, dim=1, descending=True, stable=True)[:, :k]').replace('def step(',f'def {name}(',1),'<disposable matched PV tie control>','exec'),g);stable=g[name]
finally:g.pop(name,None)
@contextlib.contextmanager
def rule(mode):
 assert cls.step is original
 if mode=='stable':cls.step=stable
 try:yield
 finally:cls.step=original

emit({'stage':'start','source_sha':'a1666d01d7dfccb0d9ec6ebb15177b300e8a4844','inventory':a.inventory,'count':len(labels),'seed':a.seed,'shape':[a.zones,a.width],'torch':torch.__version__,'CPU_anchor':anchor,'weights':CPUw,'prompts':prompts,'label_ids':labels if len(labels)<=17 else None,'full_vocab_size':n_vocab,'note':'No forced logits; actual initialized native W and natural close margins. Deterministic stock physical threshold, stochastic=False, TF32 disabled.'})
all_results={}
for device in (['cpu','cuda'] if a.device=='both' else ['cpu']):
 if device=='cuda':c.to(device);torch.cuda.synchronize()
 assert weights()==CPUw
 start=digest(c)
 emit({'stage':'device_anchor','device':device,'state_sha':start,'exact_weight_match':True,'full_state_matches_CPU':start==anchor,'gpu':torch.cuda.get_device_name(0) if device=='cuda' else None})
 for policy in ('stock','stable'):
  rows=[]
  with rule(policy),ExternalEvaluationBackupCache() as cache:
   for i,prompt in enumerate(prompts):
    orig=c._language_token_distribution;obs=[];before=int(c.chemistry.tick)
    with c.evaluation_context(external_backup_cache=cache):
     def observed(q_vec,prefix,pos,*args,**kwargs):
      ret=orig(q_vec,prefix,pos,*args,**kwargs);ts,scores,out,_=ret
      assert list(ts)==labels and scores.shape==(len(labels),) and torch.isfinite(scores).all()
      arr=scores.detach().cpu().contiguous().clone()
      order=torch.argsort(arr,descending=True,stable=True)[:5].tolist()
      obs.append({'pos':int(pos),'prefix':list(prefix),'event':bool(loop.last_spike_nonzero),'scores':arr,'scores_sha':data_sha256(arr),'top':[{'id':labels[j],'score':float(arr[j])} for j in order],'margin':float(arr[order[0]]-arr[order[1]]),'feature_sha':data_sha256(loop.last_features),'raster_sha':[data_sha256(f.spikes_by_zone) for f in out.zone_event_frames],'mesh_sha':[data_sha256(f.mesh_final_source) for f in out.zone_event_frames],'active':[list(f.active_zone_ids) for f in out.zone_event_frames]})
      return ret
     assert '_language_token_distribution' not in vars(c);c._language_token_distribution=observed
     try:
      o=c.pure_neural_generate_response(prompt,max_tokens=2,beam_width=1,branch_factor=1,mesh_recovery_extra_windows=1)
      picked=[z['decision']['selected_token_id'] for z in c.last_token_evidence_trace if z.get('decision',{}).get('committed') and z['decision'].get('selected_token_id') is not None]
      result={'prompt_index':i,'response':o['pure_weight_generated_response'],'finish':o['generation_finish_reason'],'committed_ids':picked,'ticks':int(c.chemistry.tick)-before,'steps':obs}
     finally:del c._language_token_distribution
    assert int(c.chemistry.tick)==before and weights()==CPUw
    rows.append(result)
  assert digest(c)==start
  all_results[device,policy]=rows
  # Full-vocab exact raw SHA and native top5 plus eventual paired differences
  # are retained, not 50k logits dumped to a truncated notebook response.
  show=[{**r,'steps':[{k:v for k,v in s.items() if k!='scores'} if a.inventory=='full' else {**s,'scores':s['scores'].tolist()} for s in r['steps']]} for r in rows]
  emit({'stage':'device_policy','device':device,'policy':policy,'exact_restore':True,'rows':show,'state_sha':start,'gpu_peak_mib':torch.cuda.max_memory_allocated()/2**20 if device=='cuda' else None})
if a.device=='both':
 comparisons={}
 for policy in ('stock','stable'):
  pairs=[]
  for cpu,gpu in zip(all_results['cpu',policy],all_results['cuda',policy]):
   assert cpu['prompt_index']==gpu['prompt_index']
   ca={ (s['pos'],tuple(s['prefix'])):s for s in cpu['steps']};ga={ (s['pos'],tuple(s['prefix'])):s for s in gpu['steps']}
   for key in sorted(set(ca)&set(ga)):
    u,v=ca[key],ga[key];diff=(u['scores']-v['scores']).abs()
    both=u['event'] and v['event']
    pairs.append({'prompt_index':cpu['prompt_index'],'pos':key[0],'prefix':list(key[1]),'cpu_event':u['event'],'gpu_event':v['event'],'both_eventful':both,'top1_same':u['top'][0]['id']==v['top'][0]['id'],'raw_score_max_abs_diff':float(diff.max()),'raw_score_mean_abs_diff':float(diff.mean()),'raw_score_exact':torch.equal(u['scores'],v['scores']),'cpu_margin':u['margin'],'gpu_margin':v['margin'],'feature_exact':u['feature_sha']==v['feature_sha'],'raster_exact':u['raster_sha']==v['raster_sha'],'mesh_exact':u['mesh_sha']==v['mesh_sha']})
  comparisons[policy]={'pairs':pairs,'matched_prefix_positions':len(pairs),'both_eventful':sum(r['both_eventful'] for r in pairs),'one_sided_event':sum(r['cpu_event']!=r['gpu_event'] for r in pairs),'winner_changes':sum(r['both_eventful'] and not r['top1_same'] for r in pairs),'max_raw_score_diff':max(r['raw_score_max_abs_diff'] for r in pairs) if pairs else None,'all_native_sequences_equal':sum((u['committed_ids'],u['finish'])==(v['committed_ids'],v['finish']) for u,v in zip(all_results['cpu',policy],all_results['cuda',policy]))}
 emit({'stage':'summary','comparisons':comparisons,'scope':'Same initialized owner transported; hashes device-independent, no equivalence claim where raw state or dtype differs. Real native stochastic=False and stock/stable PV control. Compare actual raw scores only on matched prefixes, no accuracy or trained G3 claim.'})
c.close()
