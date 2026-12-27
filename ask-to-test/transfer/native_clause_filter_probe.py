"""Train-only causal localization of the native CA3 fallback lexical filter.
Same real tokenizer, native full geometry, untrained frozen W, exact owner rollback.
Only disposable bound method replaces *one* length predicate; no repo code change.
The test probes whether short content words survive the actual native fallback.
"""
import argparse,hashlib,inspect,json,random,textwrap,types
from pathlib import Path
import numpy as np
import torch
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14,ExternalEvaluationBackupCache
from ziwago.organism.trainer_handoff import data_sha256
p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--zones',type=int,default=16);p.add_argument('--width',type=int,default=1024);p.add_argument('--seed',type=int,default=71);a=p.parse_args()
torch.set_num_threads(2);random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed)
def emit(row):print(json.dumps(row,ensure_ascii=False,allow_nan=False),flush=True)
def digest(c):return data_sha256(c.export_runtime_state(reuse_tensors=True,versions={}))
def evidence(x,values=False):
    z=x.detach().cpu().contiguous();r={'sha':data_sha256(z),'shape':list(z.shape)}
    if values:r['values']=z.flatten().tolist()
    return r
c=ZiwagoPureSynapticDialogueOrganismV14(root=a.assets,workers=1,cpu_threads=2,seed=a.seed,cortical_shape=(a.zones,a.width),speech_representation='coincidence',collect_telemetry=False);loop=c.spiking_language_loop;red=c.encode_text('red')[0];blue=c.encode_text('blue')[0];eos=int(c.eos_token_id);labels=[red,blue,eos];loop.ensure_tokens(labels);c.learning_enabled=False;c.life.learning_enabled=False;loop.learning_enabled=False;c.dialogue_writes_enabled=False;c.online_learning_enabled=False;c.external_online_learning_allowed=False
rows=[]
for i,(x,y) in enumerate([('lantern','cup'),('stone','leaf')]):
    for swap in (0,1):
        clr=('red','blue') if not swap else ('blue','red');scene=f'The {x} is {clr[0]} and the {y} is {clr[1]}.'
        for k,obj in enumerate((x,y)):
            prompt=scene+f' Which color is the {obj}?';rows.append({'key':f'train-{i}-{swap}-{k}','prompt':prompt,'ids':c.encode_text(prompt),'target':red if clr[k]=='red' else blue})
anchor=digest(c);w_sha=data_sha256(loop.w_projector)
method=type(c).compute_clause_attractor_poles;src=textwrap.dedent(inspect.getsource(method));needle='if len(self.decode_token(tid).strip(p_strip)) >= 4';assert src.count(needle)==1
original_stimulus=c.compute_stimulus_vec64;original_clauses=c.compute_clause_attractor_poles
modes={}
# Sham compiles the unchanged method to control for the temporary binding.
for mode,floor in [('sham_stock_4',4),('fallback_floor3',3),('fallback_nonempty',1)]:
    patched=src.replace(needle,f'if len(self.decode_token(tid).strip(p_strip)) >= {floor}')
    g=dict(method.__globals__);exec(compile(patched,'<disposable-fallback-filter>','exec'),g);modes[mode]=types.MethodType(g[method.__name__],c)
emit({'stage':'start','shape':[a.zones,a.width],'seed':a.seed,'rows':rows,'source_sha':'1a055539cb67f38c68f983d349c4dc9464847e33','anchor_sha':anchor,'W_sha':w_sha,'predicate':needle,'modes':list(modes)})
results={}
with ExternalEvaluationBackupCache() as cache:
    for mode,changed in modes.items():
        cases=[]
        for r in rows:
            before=int(c.chemistry.tick);stim=[]
            with c.evaluation_context(external_backup_cache=cache):
                def observe(ids):
                    caller=inspect.currentframe().f_back.f_code.co_name;out=original_stimulus(ids)
                    stim.append({'caller':caller,'ids':[int(x) for x in ids],'decoded':[c.decode_token(int(x)) for x in ids],'output':evidence(out,True)})
                    return out
                assert 'compute_clause_attractor_poles' not in vars(c) and 'compute_stimulus_vec64' not in vars(c);c.compute_clause_attractor_poles=changed;c.compute_stimulus_vec64=observe
                try:
                    c.last_token_evidence_trace=[];raw=c.compute_stimulus_vec64(c.encode_text(r['prompt']));c.moe_cortex.release_fast_spike_adaptation();bind=c.role_filler_binder.extract_slot_bindings(r['prompt'])
                    q,poles,_=c._prepare_language_query(r['prompt'],raw,use_ngrams=False,role_filler_bindings=bind,fast=True);c.son_column.reset_for_new_stimulus(q,initial_epistemic_drive=1.0);q=c._decoder_query(q,poles)
                    ids,scores,out,_=c._language_token_distribution(q,[],0,use_tdr=True,capture_channel_norms=True)
                    assert ids==labels and scores.shape==(len(labels),)
                    cases.append({'key':r['key'],'target':r['target'],'stimulus_calls':stim,'pole_count':len(poles),'ca3_resonance':float(c.last_ca3_top1_resonance),'selected_ca3_indexes':list(c.last_selected_ca3_pole_indices),'query':evidence(q,True),'presented':evidence(out.presented_input,True),'feature':evidence(loop.last_features,True),'event':bool(loop.last_spike_nonzero),'frames':[{'tick':int(f.tick_id),'active':list(f.active_zone_ids),'raster_sha':data_sha256(f.spikes_by_zone),'mesh_source_sha':data_sha256(f.mesh_final_source)} for f in out.zone_event_frames],'ticks':int(c.chemistry.tick)-before})
                finally:del c.compute_clause_attractor_poles;del c.compute_stimulus_vec64
            assert int(c.chemistry.tick)==before and data_sha256(loop.w_projector)==w_sha
        results[mode]=cases;emit({'stage':'mode','mode':mode,'rows':cases,'cache_hits':cache.hits,'cache_misses':cache.misses})
assert digest(c)==anchor
summary={}
for mode,rs in results.items():
    by={r['key']:r for r in rs};pairs=[]
    for i in (0,1):
        for k in (0,1):
            x,y=by[f'train-{i}-0-{k}'],by[f'train-{i}-1-{k}'];assert x['target']!=y['target']
            sx,sy=x['stimulus_calls'][-1],y['stimulus_calls'][-1]
            # Fresh CA3 fallback yields the final compute call in this fixture;
            # record each upstream call rather than infer an unobserved one.
            assert sx['caller']=='compute_clause_attractor_poles' and sy['caller']=='compute_clause_attractor_poles'
            pairs.append({'pair':[x['key'],y['key']],'both_eventful':x['event'] and y['event'],'fallback_ids_equal':sx['ids']==sy['ids'],'fallback_tokens_a':sx['decoded'],'fallback_tokens_b':sy['decoded'],'query_equal':x['query']['values']==y['query']['values'],'presented_equal':x['presented']['values']==y['presented']['values'],'feature_equal':x['feature']['values']==y['feature']['values']})
    summary[mode]={'pairs':pairs,'exact_fallback_id_collisions':sum(x['fallback_ids_equal'] for x in pairs),'exact_query_collisions':sum(x['query_equal'] for x in pairs),'exact_feature_collisions':sum(x['feature_equal'] and x['both_eventful'] for x in pairs),'joint_event_pairs':sum(x['both_eventful'] for x in pairs)}
emit({'stage':'summary','modes':summary,'anchor_restored':True,'W_unchanged':True,'limitations':'fresh CA3 no recalled learned poles, training-only diagnostic; changing the fallback predicate is an isolated causal ablation only; no fit or free-generation claim, no production modification'})
c.close()
