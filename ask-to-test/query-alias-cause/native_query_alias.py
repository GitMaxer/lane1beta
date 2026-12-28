"""Public CPU natural near-margin screen on source-reconstructed A owner.
No score perturbation, teacher target, or inferred rank from silent event.
Full 50,257 native candidates; actual free greedy decisions.
"""
import argparse,json,random,functools,gzip
from pathlib import Path
import numpy as np
import torch
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14,ExternalEvaluationBackupCache
from ziwago.organism.trainer_handoff import data_sha256,runtime_source_sha256
from tools.probes.native_full_vocab_retention import panel,capture,training_arrays,sphere_competitor_fit,check_vocab,digest
p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--seed',type=int,required=True);p.add_argument('--screen',type=Path,required=True);a=p.parse_args()
torch.set_num_threads(1);random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed)
def emit(row):print(json.dumps(row,ensure_ascii=False,allow_nan=False),flush=True)
def sha(x):return data_sha256(x.detach().cpu().contiguous()) if isinstance(x,torch.Tensor)else data_sha256(x)
core=ZiwagoPureSynapticDialogueOrganismV14(root=a.assets,workers=1,cpu_threads=1,seed=a.seed,cortical_shape=(4,256),speech_representation='coincidence',collect_telemetry=False)
loop=core.spiking_language_loop;ids=list(range(50257));loop.ensure_tokens(ids);check_vocab(core,ids)
core.learning_enabled=False;core.life.learning_enabled=False;loop.learning_enabled=False;core.online_learning_enabled=False;core.dialogue_writes_enabled=False;core.external_online_learning_allowed=False
cases,_=panel(core,size='tiny');train=[r for r in cases if r.family=='A' and r.split=='train']
for col in core.moe_cortex.columns:col.pyr.cfg.stochastic=True
# Fixed panel, independent from training; no targets supplied to free scoring.
objects=('mug','scarf','frame','book','vase','badge')
colors=('green','yellow','orange','purple')
wrappers=('The {obj} is painted {color}. What color is the {obj}?','A {color} {obj} sits on a table. Describe the color.')
prompts=[(f'lexical-{i}-{j}-{k}',t.format(obj=obj,color=color))for i,obj in enumerate(objects)for j,color in enumerate(colors)for k,t in enumerate(wrappers)]
for i,(l,r) in enumerate((('clock','folder'),('spoon','bottle'),('pencil','hat'),('chair','shoe'))):
 cc=colors[:2] if i<2 else colors[2:]
 for ass in (0,1):
  x,y=cc if ass==0 else cc[::-1]
  for role,obj in enumerate((l,r)):
   prompts.append((f'role-{i}-{ass}-{role}',f'The {l} is {x} while the {r} is {y}. What color is the {obj}?'))
assert len(prompts)==64 and len({tuple(core.encode_text(t))for _,t in prompts})==64
assert set(tuple(core.encode_text(t))for _,t in prompts).isdisjoint(tuple(core.encode_text(r.prompt))for r in train)
anchor=digest(core);oldW=loop.w_projector.detach().clone()
emit({'stage':'start','source_commit':'5efa67e35fc44ecc0d2fe97d071442ce73ee8c3f','runtime_source_sha':runtime_source_sha256(),'torch':torch.__version__,'seed':a.seed,'shape':[4,256],'native_vocab':len(ids),'initial':anchor,'initial_W_sha':sha(oldW),'prompts':[{'key':k,'prompt':t,'ids':core.encode_text(t)}for k,t in prompts],'predetermined_margin_buckets':[.01,.001,.00001,.0000012]})
with ExternalEvaluationBackupCache() as cache:cap=[capture(core,r,ids,cache,recovery=1,release=True)for r in train]
assert digest(core)==anchor
x,y=training_arrays(cap);W,support,detail=sphere_competitor_fit(oldW,x,y,ids,ridge=.1,max_iter=40);loop.w_projector.copy_(W);del W,oldW
fitted=digest(core);emit({'stage':'fitted','A_train_events':sum(len(z[1])for z in cap),'fit_W_sha':sha(loop.w_projector),'fit_owner':fitted,'support':list(support)})
ref=[json.loads(l)for l in gzip.open(a.screen,'rt')];origfit=next(r for r in ref if r['stage']=='fitted');assert fitted==origfit['fit_owner'] and sha(loop.w_projector)==origfit['fit_W_sha'];expected={r['key']:r for r in ref if r['stage']=='case'}

# Predeclared exact prior mug/vase collision witnesses, two other long object controls
# and independent short-word controls. Two existing source query preparation options.
prompts=[(k,t)for k,t in prompts if k.startswith(('lexical-0-','lexical-4-'))]
prompts += [(f'control-{obj}-{j}',f'The {obj} is painted {color}. What color is the {obj}?')for obj in ('hat','cup','scarf','frame')for j,color in enumerate(('green','orange'))]
assert len(prompts)==24
orig=core._language_token_distribution
methods=('compute_stimulus_vec64','clause_content_ids','_prepare_language_query')
orig_methods={m:getattr(core,m)for m in methods};readout=core.dendritic_plateau_readout;orig_clean=readout.clean_up_stimulus_in_ca3_attractor
emit({'stage':'geometry','native_attractor_count':int(readout.w_ca3_attractors.shape[0]),'native_episode_count':len(core.life.hippo.episodic.episodes),'modes':['native','consistent'],'prespecified_pairs':prompts})
with ExternalEvaluationBackupCache() as cache:
 for key,prompt in prompts:
  for mode in ('native','consistent'):
   observations=[];traces=[];in_prep=[False]
   with core.evaluation_context(external_backup_cache=cache):
    @functools.wraps(orig_methods['compute_stimulus_vec64'])
    def stim(token_ids,*args,**kwargs):
     out=orig_methods['compute_stimulus_vec64'](token_ids,*args,**kwargs)
     traces.append({'path':'dense_stimulus','phase':'prep'if in_prep[0]else 'other','ids':list(token_ids),'pieces':[core.decode_token(t)for t in token_ids],'sha':sha(out)})
     return out
    @functools.wraps(orig_methods['clause_content_ids'])
    def content(token_ids,*args,**kwargs):
     out=orig_methods['clause_content_ids'](token_ids,*args,**kwargs)
     traces.append({'path':'clause_content','input_ids':list(token_ids),'retained_ids':list(out),'pieces':[core.decode_token(t)for t in out]})
     return out
    @functools.wraps(orig_clean)
    def clean(vec,*args,**kwargs):
     out=orig_clean(vec,*args,**kwargs);p,info=out
     traces.append({'path':'native_cleanup','input_sha':sha(vec),'output_sha':sha(p),'q_sdr_sha':sha(kwargs.get('q_sdr2048'))if kwargs.get('q_sdr2048')is not None else None,
                    'actual_pole_candidates':[float(x[0])for x in info]if info else []})
     return out
    @functools.wraps(orig_methods['_prepare_language_query'])
    def prep(prompt_arg,q_raw,*args,**kwargs):
     traces.append({'path':'prep_input','raw_query_sha':sha(q_raw),'text_ids':core.encode_text(prompt_arg)})
     in_prep[0]=True
     try:out=orig_methods['_prepare_language_query'](prompt_arg,q_raw,*args,**kwargs)
     finally:in_prep[0]=False
     q,poles,_=out
     traces.append({'path':'prep_return','chosen_sha':sha(q),'pole_sha':[sha(p)for p in poles],'actual_selected_ca3_indices':list(core.last_selected_ca3_pole_indices),'resonances':list(core.last_selected_ca3_pole_resonances)})
     return out
    @functools.wraps(orig)
    def observer(q_vec,prefix,pos,*args,**kwargs):
     assert not prefix and int(pos)==0 and not observations
     before=int(core.chemistry.tick);ret=orig(q_vec,prefix,pos,*args,**kwargs);tokens,scores,out,_=ret
     check_vocab(core,ids);assert list(tokens)==ids and scores.shape==(len(ids),)and torch.isfinite(scores).all()
     active=bool(loop.last_spike_nonzero);top=torch.topk(scores,2);winner=int(scores.argmax())
     observations.append({'eventful':active,'score_sha':sha(scores),'query_sha':sha(q_vec),'feature_sha':sha(loop.last_features),'raw_argmax':ids[winner]if active else None,
        'top2_ids':[ids[int(i)]for i in top.indices]if active else [],'margin':float(top.values[0]-top.values[1])if active else None,'tick_before':before,'tick_after':int(core.chemistry.tick),
        'frames':[{'tick':int(f.tick_id),'raster_sha':sha(f.spikes_by_zone),'mesh_sha':sha(f.mesh_final_source)}for f in out.zone_event_frames]})
     return ret
    core.compute_stimulus_vec64=stim;core.clause_content_ids=content;core._prepare_language_query=prep;readout.clean_up_stimulus_in_ca3_attractor=clean;core._language_token_distribution=observer
    start=int(core.chemistry.tick)
    try:
     g=core.pure_neural_generate_response(prompt,max_tokens=1,use_ngrams=False,beam_width=1,branch_factor=1,mesh_recovery_extra_windows=1,release_adaptation=True,query_preparation_mode=mode)
     picked=[z['decision']['selected_token_id']for z in core.last_token_evidence_trace if z.get('decision',{}).get('committed')and z['decision'].get('selected_token_id')is not None]
     tick=int(core.chemistry.tick)-start
    finally:
     del core.compute_stimulus_vec64;del core.clause_content_ids;del core._prepare_language_query;del readout.clean_up_stimulus_in_ca3_attractor;del core._language_token_distribution
    assert len(observations)==1 and (not picked or picked[0]==observations[0]['raw_argmax'])
    row={'stage':'case','seed':a.seed,'key':key,'mode':mode,'prompt':prompt,'native_committed_ids':picked,'finish':g['generation_finish_reason'],'physical_ticks':tick,'trace':traces,**observations[0]}
    if mode=='native' and key in expected:
     for field in ('score_sha','query_sha','feature_sha','raw_argmax','native_committed_ids','physical_ticks'):assert row[field]==expected[key][field],(key,field)
   assert int(core.chemistry.tick)==start
   emit(row)
assert digest(core)==fitted
emit({'stage':'summary','status':'completed','exact_owner_restore':True})
core.close()
