"""Train-only matched causal feature localization on the previously fixed
short-BPE panel. Actual native queries, CA3, Mesh and SLL, no learning/fit.
The only intervention is a temporary one-line fallback length change and/or
the existing opt-in consistent preparation. Exact restored frozen owner.
"""
import argparse,collections,gzip,hashlib,inspect,json,random,textwrap,types,time
from pathlib import Path
import numpy as np
import torch
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14,ExternalEvaluationBackupCache
from ziwago.organism.trainer_handoff import data_sha256
from exact_eval_comparison import experiment

p=argparse.ArgumentParser()
p.add_argument('--assets',type=Path,required=True)
p.add_argument('--panel-receipt',type=Path,required=True)
p.add_argument('--source-sha',default='fe508f8b7cb3d53e5adfd6ba9eee9f0f45c46267')
p.add_argument('--seed',type=int,required=True)
p.add_argument('--zones',type=int,default=16)
p.add_argument('--width',type=int,default=1024)
p.add_argument('--mode',choices=['stock','lazy_scalar','lazy_unpacked_cpu'],default='lazy_unpacked_cpu')
a=p.parse_args()
torch.set_num_threads(2);random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed)
def emit(x): print(json.dumps(x,ensure_ascii=False,allow_nan=False),flush=True)
def digest(c):return data_sha256(c.export_runtime_state(reuse_tensors=True,versions={}))
def ev(x):
 t=x.detach().cpu().contiguous()
 return {'sha':data_sha256(t),'shape':list(t.shape),'values':t.flatten().tolist()}
def diff(x,y):
 assert x['shape']==y['shape']
 u=np.array(x['values'],dtype=np.float64);v=np.array(y['values'],dtype=np.float64)
 return {'exact':x['sha']==y['sha'] and np.array_equal(u,v),'l2':float(np.linalg.norm(u-v)),'max_abs':float(np.max(np.abs(u-v)))}
with gzip.open(a.panel_receipt,'rt') as f:panel=json.loads(next(f))
assert panel['stage']=='start' and panel['seed']==a.seed
rows=[r for r in panel['rows'] if r['split']=='train']
assert len(rows)==16
c=ZiwagoPureSynapticDialogueOrganismV14(root=a.assets,workers=1,cpu_threads=2,seed=a.seed,cortical_shape=(a.zones,a.width),speech_representation='coincidence',collect_telemetry=False)
loop=c.spiking_language_loop
labels=list(panel['output_ids'].values())+[panel['eos']]
loop.ensure_tokens(labels)
c.learning_enabled=False;c.life.learning_enabled=False;loop.learning_enabled=False;c.online_learning_enabled=False;c.dialogue_writes_enabled=False;c.external_online_learning_allowed=False
assert list(loop.token_ids)==labels
for r in panel['rows']:assert c.encode_text(r['prompt'])==r['ids']
anchor=digest(c);W=data_sha256(loop.w_projector)
# The prior full panel populates tokenizer caches with every row even before
# first evaluation; reconstruct those calls and verify the actual initial W.
assert W==panel['initial_W_sha']
fn=type(c).compute_clause_attractor_poles
source=textwrap.dedent(inspect.getsource(fn))
needle='if len(self.decode_token(tid).strip(p_strip)) >= 4'
assert source.count(needle)==1
# Compile in original live module globals, under unique temporary name.
modes=[('stock',4,'native'),('floor3',3,'native'),('consistent',4,'consistent'),('floor3_consistent',3,'consistent')]
methods={}
for name,floor,querymode in modes:
 code=source.replace(needle,f'if len(self.decode_token(tid).strip(p_strip)) >= {floor}')
 newname='_ask_test_short_ca3_'+name
 code=code.replace('def compute_clause_attractor_poles(',f'def {newname}(',1)
 g=fn.__globals__;assert newname not in g
 try:
  exec(compile(code,'<disposable matched CA3 fallback>','exec'),g);methods[name]=types.MethodType(g[newname],c)
 finally:g.pop(newname,None)
original_stimulus=c.compute_stimulus_vec64;original_clause=c.compute_clause_attractor_poles
emit({'stage':'start','source_sha':a.source_sha,'seed':a.seed,'shape':[a.zones,a.width],'torch':torch.__version__,'panel_receipt_sha256':hashlib.sha256(a.panel_receipt.read_bytes()).hexdigest(),'anchor_sha':anchor,'prior_initial_sha':panel['initial_sha'],'W_sha':W,'prior_W_exact':True,'rows':rows,'labels':labels,'fallback_predicate':needle,'modes':modes,'mode':a.mode})
results={}
with experiment(a.mode),ExternalEvaluationBackupCache() as cache:
 for name,floor,querymode in modes:
  cases=[];t0=time.perf_counter()
  for r in rows:
   before=int(c.chemistry.tick);stim=[]
   with c.evaluation_context(external_backup_cache=cache):
    # Every actual native stimulus call, including fallback last call.
    def observed(ids):
     caller=inspect.currentframe().f_back.f_code.co_name
     out=original_stimulus(ids)
     stim.append({'caller':caller,'ids':[int(x) for x in ids],'decoded':[c.decode_token(int(x)) for x in ids],'vector':ev(out)})
     return out
    assert 'compute_clause_attractor_poles' not in vars(c) and 'compute_stimulus_vec64' not in vars(c)
    c.compute_clause_attractor_poles=methods[name];c.compute_stimulus_vec64=observed
    try:
     c.last_token_evidence_trace=[];raw=c.compute_stimulus_vec64(c.encode_text(r['prompt']))
     c.moe_cortex.release_fast_spike_adaptation()
     bindings=c.role_filler_binder.extract_slot_bindings(r['prompt'])
     canonical=c.role_filler_binder.rewrite_utterance_to_canonical_for_ca3(r['prompt'],bindings)
     q,poles,_=c._prepare_language_query(r['prompt'],raw,use_ngrams=False,role_filler_bindings=bindings,fast=True,query_preparation_mode=querymode)
     prep=q
     c.son_column.reset_for_new_stimulus(q,initial_epistemic_drive=1.0);q=c._decoder_query(q,poles)
     ids,scores,out,_=c._language_token_distribution(q,[],0,use_tdr=True,capture_channel_norms=True,mesh_recovery_extra_windows=1)
     assert ids==labels and scores.shape==(len(labels),) and torch.isfinite(scores).all()
     ledger=c.last_token_evidence_trace[-1]
     event=bool(ledger.get('mesh_event_available',False));assert event==bool(loop.last_spike_nonzero)
     # Prior probe observed the last clause caller is the fallback with no
     # recalled pole. Verify rather than assume that this fresh owner matches.
     calls=[z for z in stim if z['caller'].endswith('compute_clause_attractor_poles') or z['caller'].startswith('_ask_test_short_ca3')]
     assert calls,stim
     assert len(poles)==1 and not c.last_selected_ca3_pole_indices
     fallback=calls[-1]
     cases.append({'key':r['key'],'kind':r['kind'],'pair':r['pair'],'target':r['target'],'bindings':bindings,'canonical':canonical,'stimulus_calls':stim,'fallback':fallback,'raw':ev(raw),'native_pole':ev(poles[0]),'prepared':ev(prep),'query':ev(q),'presented':ev(out.presented_input),'feature':ev(loop.last_features),'event':event,'pred_untrained':int(ids[int(scores.argmax())]) if event else None,'frames':[{'tick':int(f.tick_id),'active':list(f.active_zone_ids),'raster_sha':data_sha256(f.spikes_by_zone),'mesh_source_sha':data_sha256(f.mesh_final_source),'mesh_winners':int(f.mesh_final_source.ge(0).sum())} for f in out.zone_event_frames],'physical_ticks':int(c.chemistry.tick)-before})
    finally:
     del c.compute_clause_attractor_poles;del c.compute_stimulus_vec64
   assert int(c.chemistry.tick)==before and data_sha256(loop.w_projector)==W
  assert digest(c)==anchor
  results[name]=cases
  emit({'stage':'mode','mode':name,'rows':cases,'exact_anchor_restored':True,'elapsed_s':time.perf_counter()-t0,'cache_hits':cache.hits,'cache_misses':cache.misses})
summary={}
for mode,cases in results.items():
 by=collections.defaultdict(list)
 for r in cases:by[r['pair']].append(r)
 pairs=[]
 for key,rs in by.items():
  assert len(rs)==2 and rs[0]['target']!=rs[1]['target']
  x,y=rs
  pairs.append({'pair':key,'kind':x['kind'],'keys':[x['key'],y['key']],'both_eventful':x['event'] and y['event'],'binding_equal':x['bindings']==y['bindings'],'canonical_equal':x['canonical']==y['canonical'],'fallback_ids_equal':x['fallback']['ids']==y['fallback']['ids'],'fallback_tokens':[x['fallback']['decoded'],y['fallback']['decoded']],**{k:diff(x[k],y[k]) for k in ('raw','native_pole','prepared','query','presented','feature')}})
 groups=collections.defaultdict(list)
 for r in cases:
  if r['event']:groups[r['feature']['sha']].append(r['target'])
 # Upper bound for ANY deterministic classifier of exactly these features.
 ceiling=sum(max(collections.Counter(v).values()) for v in groups.values())
 summary[mode]={'pairs':pairs,'eventful':sum(r['event'] for r in cases),'exact_feature_ceiling':ceiling,'joint_event_pairs':sum(x['both_eventful'] for x in pairs),'fallback_aliases':sum(x['fallback_ids_equal'] for x in pairs),'query_aliases':sum(x['query']['exact'] for x in pairs),'feature_aliases':sum(x['feature']['exact'] and x['both_eventful'] for x in pairs),'copy_feature_aliases':sum(x['kind']=='copy' and x['feature']['exact'] and x['both_eventful'] for x in pairs),'relation_feature_aliases':sum(x['kind']=='relation' and x['feature']['exact'] and x['both_eventful'] for x in pairs)}
emit({'stage':'summary','modes':summary,'anchor_restored':digest(c)==anchor,'W_unchanged':data_sha256(loop.w_projector)==W,'limits':'Train-only observations, distinct features are not proof of learned or heldout accuracy. Floor3 is disposable, not runtime/default modification.'})
c.close()
