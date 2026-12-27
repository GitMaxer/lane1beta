"""Localize exact context-feature collisions from the train-only paired panel.
Fresh native full-size owner; fixed stock W; real public BPE, 8 training prompts.
Targeted bypass returns the input to precisely one native temporal transmission,
while calling the original and preserving its telemetry. No source edits, no fit,
no replacement decoder, no holdout use; exact anchor restored after every arm.
"""
import argparse,collections,hashlib,inspect,json,random,time
from pathlib import Path
import numpy as np
import psutil
import torch
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14,ExternalEvaluationBackupCache
from ziwago.organism.trainer_handoff import data_sha256
p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--zones',type=int,default=16);p.add_argument('--width',type=int,default=1024);p.add_argument('--seed',type=int,default=71);a=p.parse_args()
torch.set_num_threads(2);random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed)
def emit(row):print(json.dumps(row,ensure_ascii=False,allow_nan=False),flush=True)
def digest(c):return data_sha256(c.export_runtime_state(reuse_tensors=True,versions={}))
def evidence(t,include_values=False):
    if t is None:return None
    t=t.detach().cpu().contiguous();r={'sha':data_sha256(t),'shape':list(t.shape),'dtype':str(t.dtype)}
    if include_values:r['values']=t.flatten().tolist()
    return r
c=ZiwagoPureSynapticDialogueOrganismV14(root=a.assets,workers=1,cpu_threads=2,seed=a.seed,cortical_shape=(a.zones,a.width),speech_representation='coincidence',collect_telemetry=False)
loop=c.spiking_language_loop;red=c.encode_text('red')[0];blue=c.encode_text('blue')[0];eos=int(c.eos_token_id);labels=[red,blue,eos];loop.ensure_tokens(labels);c.learning_enabled=False;c.life.learning_enabled=False;loop.learning_enabled=False;c.dialogue_writes_enabled=False;c.online_learning_enabled=False;c.external_online_learning_allowed=False
rows=[]
for i,(x,y) in enumerate([('lantern','cup'),('stone','leaf')]):
    for swap in (0,1):
        clr=('red','blue') if not swap else ('blue','red')
        scene=f'The {x} is {clr[0]} and the {y} is {clr[1]}.'
        for k,obj in enumerate((x,y)):
            prompt=scene+f' Which color is the {obj}?';rows.append({'key':f'train-{i}-{swap}-{k}','prompt':prompt,'ids':c.encode_text(prompt),'target': red if clr[k]=='red' else blue})
# Identical real training prompt IDs and stock seed; no claim of byte-identical
# whole historical anchor because this probe has a restricted BPE prompt cache.
anchor=digest(c);w_sha=data_sha256(loop.w_projector)
asset_sha={f:hashlib.sha256((a.assets/'data'/'gpt2'/f).read_bytes()).hexdigest() for f in ('vocab.json','merges.txt')}
emit({'stage':'start','shape':[a.zones,a.width],'seed':a.seed,'torch':torch.__version__,'anchor_sha':anchor,'W_sha':w_sha,'asset_sha':asset_sha,'rows':rows,'modes':['stock','sensory_bypass','mesh_bypass','both_bypass','ordered_consistent'],'source_sha':'1a055539cb67f38c68f983d349c4dc9464847e33'})
orig=c._transmit_temporal_vector;results={};frame_keys=('router_input','spikes_by_zone','zone_afferents','mesh_activity','mesh_final_source')
with ExternalEvaluationBackupCache() as cache:
    for mode in ('stock','sensory_bypass','mesh_bypass','both_bypass','ordered_consistent'):
        cases=[]
        for r in rows:
            before=int(c.chemistry.tick);calls=[]
            with c.evaluation_context(external_backup_cache=cache):
                def observed(x):
                    caller=inspect.currentframe().f_back.f_code.co_name
                    normal=orig(x);intervene=(caller=='compute_stimulus_vec64' and mode in ('sensory_bypass','both_bypass')) or (caller=='_language_token_components' and mode in ('mesh_bypass','both_bypass'))
                    returned=x if intervene else normal
                    calls.append({'caller':caller,'input':evidence(x,True),'native_output':evidence(normal,True),'returned_output':evidence(returned,True),'bypass':intervene})
                    return returned
                assert '_transmit_temporal_vector' not in vars(c);c._transmit_temporal_vector=observed
                try:
                    c.last_token_evidence_trace=[];raw=c.compute_stimulus_vec64(c.encode_text(r['prompt']));c.moe_cortex.release_fast_spike_adaptation();bind=c.role_filler_binder.extract_slot_bindings(r['prompt'])
                    q,poles,_=c._prepare_language_query(r['prompt'],raw,use_ngrams=False,role_filler_bindings=bind,fast=True,query_preparation_mode='consistent' if mode=='ordered_consistent' else 'native')
                    c.son_column.reset_for_new_stimulus(q,initial_epistemic_drive=1.0);q=c._decoder_query(q,poles)
                    ids,scores,out,_=c._language_token_distribution(q,[],0,use_tdr=True,capture_channel_norms=True)
                    assert ids==labels and scores.shape==(len(labels),)
                    frames=[{'tick':int(f.tick_id),'active':list(f.active_zone_ids),**{k:evidence(getattr(f,k,None)) for k in frame_keys}} for f in out.zone_event_frames]
                    record={'key':r['key'],'target':r['target'],'raw':evidence(raw,True),'query':evidence(q,True),'presented':evidence(out.presented_input,True),'frames':frames,'feature':evidence(loop.last_features,True),'event':bool(loop.last_spike_nonzero),'selected':int(ids[int(scores.argmax())]) if loop.last_spike_nonzero else None,'calls':calls,'ticks':int(c.chemistry.tick)-before}
                finally:del c._transmit_temporal_vector
            assert int(c.chemistry.tick)==before and data_sha256(loop.w_projector)==w_sha
            cases.append(record)
        results[mode]=cases;emit({'stage':'mode','mode':mode,'rows':cases,'cache_hits':cache.hits,'cache_misses':cache.misses,'rss_mib':psutil.Process().memory_info().rss/2**20})
final=digest(c);assert final==anchor,('restore mismatch',anchor,final)
def difference(x,y):
    if x is None or y is None:return None
    a=np.asarray(x['values'],dtype=float);b=np.asarray(y['values'],dtype=float);return {'exact':x['sha']==y['sha'] and np.array_equal(a,b),'max_abs':float(np.max(np.abs(a-b))),'l2':float(np.linalg.norm(a-b))}
summary={}
for mode,cases in results.items():
    by={r['key']:r for r in cases};pairs=[]
    for i in (0,1):
        for k in (0,1):
            x,y=by[f'train-{i}-0-{k}'],by[f'train-{i}-1-{k}'];assert x['target']!=y['target']
            calls=[]
            for xx,yy in zip(x['calls'],y['calls']):
                assert xx['caller']==yy['caller'];calls.append({'caller':xx['caller'],'bypass':xx['bypass'],'input':difference(xx['input'],yy['input']),'native_output':difference(xx['native_output'],yy['native_output']),'returned':difference(xx['returned_output'],yy['returned_output'])})
            frames=[]
            for fx,fy in zip(x['frames'],y['frames']):frames.append({k:fx[k]['sha']==fy[k]['sha'] if fx[k] is not None and fy[k] is not None else None for k in frame_keys})
            pairs.append({'pair':[x['key'],y['key']],'both_eventful':x['event'] and y['event'],'raw':difference(x['raw'],y['raw']),'query':difference(x['query'],y['query']),'presented':difference(x['presented'],y['presented']),'feature':difference(x['feature'],y['feature']),'calls':calls,'frames_exact':frames})
    summary[mode]={'pairs':pairs,'exact_feature_collision_pairs':sum(x['feature']['exact'] and x['both_eventful'] for x in pairs),'joint_event_pairs':sum(x['both_eventful'] for x in pairs)}
emit({'stage':'summary','modes':summary,'exact_anchor_restored':True,'W_sha':w_sha,'limitations':'train-only diagnostic, eight original prompts, no fit; targeted bypass is temporary experimental intervention, not suggested default; feature distinction alone does not establish contextual competence'})
c.close()
