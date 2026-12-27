"""Independent native Flat context/EOS transfer, limited 3-token vocabulary.
Uses public GPT-2 BPE/VSA, fresh stock Flat/Coincidence SLL, no checkpoints,
real query prefill and native distribution, train-only LocalProjector, actual
free generation through public native entry point. Every question is evaluated
from a read-only rollback anchor. No target is sent into free generation.
"""
import argparse, collections, hashlib, json, os, random, statistics, time
from pathlib import Path
import numpy as np
import psutil
import torch
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14, ExternalEvaluationBackupCache
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.cognition.language.local_projector import LocalProjector

p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--zones',type=int,required=True);p.add_argument('--width',type=int,required=True);p.add_argument('--seed',type=int,default=71);p.add_argument('--device',choices=['cpu','cuda'],default='cpu');p.add_argument('--panel',choices=['full','pilot'],default='full');p.add_argument('--query-mode',choices=['native','consistent','angle_control'],default='native');a=p.parse_args()
proc=psutil.Process();torch.set_num_threads(2);random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed)
if a.device=='cuda':
    assert torch.cuda.is_available();torch.cuda.manual_seed_all(a.seed);torch.cuda.set_per_process_memory_fraction(.60)
torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False

def emit(row):print(json.dumps(row,ensure_ascii=False,allow_nan=False),flush=True)
def rss():return proc.memory_info().rss/2**20
def sync():
    if a.device=='cuda':torch.cuda.synchronize()
def digest(c):return data_sha256(c.export_runtime_state(reuse_tensors=True,versions={}))
assets=a.assets/'data'/'gpt2';asset_sha={n:hashlib.sha256((assets/n).read_bytes()).hexdigest() for n in ('vocab.json','merges.txt')}
emit({'stage':'start','shape':[a.zones,a.width],'seed':a.seed,'device':a.device,'torch':torch.__version__,'threads':torch.get_num_threads(),'asset_sha':asset_sha,'panel':a.panel,'query_mode':a.query_mode,'rss_mib':rss(),'gpu':torch.cuda.get_device_name(0) if a.device=='cuda' else None})
c=ZiwagoPureSynapticDialogueOrganismV14(root=a.assets,workers=1,cpu_threads=2,seed=a.seed,cortical_shape=(a.zones,a.width),speech_representation='coincidence',collect_telemetry=False);c.to(a.device)
loop=c.spiking_language_loop; red=c.encode_text('red');blue=c.encode_text('blue');assert len(red)==len(blue)==1 and red!=blue
red,blue=red[0],blue[0];eos=int(c.eos_token_id);labels=[red,blue,eos];loop.ensure_tokens(labels);assert list(loop.token_ids)==labels
assert getattr(loop,'decoder_axis',None) is None
# Freeze physiology learning in all arms; native default fast physiological state
# remains live during each actual query; evaluation_context restores afterward.
c.learning_enabled=False;c.life.learning_enabled=False;loop.learning_enabled=False;c.dialogue_writes_enabled=False;c.online_learning_enabled=False;c.external_online_learning_allowed=False
assert c.life.cfg.ticks_per_token==4
pairs=[('lantern','cup'),('stone','leaf'),('book','chair'),('bell','boat')]
novel=[('kite','drum'),('bowl','shoe')]
if a.panel=='pilot':pairs=pairs[:2];novel=novel[:1]

def group(split,objs,wrapper):
    rows=[]
    for i,(x,y) in enumerate(objs):
        for swap in (0,1):
            clr=('red','blue') if not swap else ('blue','red')
            scene=(f'The {x} is {clr[0]} and the {y} is {clr[1]}.' if wrapper=='train' else
                   f'On the table, a {x} is {clr[0]} while a {y} is {clr[1]}.')
            for k,obj in enumerate((x,y)):
                prompt=scene+(f' Which color is the {obj}?' if wrapper=='train' else f' Name the color of the {obj}.')
                rows.append({'key':f'{split}-{i}-{swap}-{k}','pair':f'{split}-{i}-{swap}','split':split,'scene':scene,'question_object':obj,'prompt':prompt,'prompt_ids':c.encode_text(prompt),'target':red if clr[k]=='red' else blue,'target_text':clr[k]})
    return rows
train=group('train',pairs,'train');familiar=group('wrapper',pairs[:max(1,len(pairs)//2)],'new');reserve=group('novel',novel,'new');all_rows=train+familiar+reserve
assert len({tuple(x['prompt_ids']) for x in all_rows})==len(all_rows)
for split in ('train','wrapper','novel'):
    rows=[r for r in all_rows if r['split']==split]
    assert collections.Counter(r['target'] for r in rows)=={red:len(rows)//2,blue:len(rows)//2}
    for pair in {r['pair'] for r in rows}:
        group_rows=[r for r in rows if r['pair']==pair];assert len(group_rows)==2 and group_rows[0]['scene']==group_rows[1]['scene'] and group_rows[0]['target']!=group_rows[1]['target']
# The prompt dataset and output vocabulary are fixed before any capture/fit.
# Every prompt includes both color tokens, both color assignments and both questions.
initial_w=loop.w_projector.detach().clone();initial_w_sha=data_sha256(initial_w);initial_state=digest(c)
emit({'stage':'panel','train':len(train),'wrapper':len(familiar),'novel':len(reserve),'labels':{str(k):c.decode_token(k) for k in labels},'rows':all_rows,'initial_w_sha':initial_w_sha,'initial_state_sha':initial_state,'stock_cm':float(c.moe_cortex.columns[0].pyr.cfg.c_m),'stock_refractory':int(c.moe_cortex.columns[0].pyr.cfg.refractory),'stock_stochastic':bool(c.moe_cortex.columns[0].pyr.cfg.stochastic),'candidate_count':len(labels),'rss_mib':rss()})

# Diagnostic teacher-forced capture: reproduce the native fast prefill, role
# bindings, decoder query and initial SON reset. Target is observed only after
# a physical prediction; EOS uses the teacher prefix. Unlike the public free
# search, this path does not advance SON after each chosen token; free eval is
# therefore independent, never inferred from this diagnostic.
def teacher(r,cache,acc=None,feature_list=None):
    t=time.perf_counter();before=int(c.chemistry.tick)
    with c.evaluation_context(external_backup_cache=cache):
        c.last_token_evidence_trace=[]
        raw=c.compute_stimulus_vec64(c.encode_text(r['prompt']));c.moe_cortex.release_fast_spike_adaptation()
        binds=c.role_filler_binder.extract_slot_bindings(r['prompt'])
        q,poles,_=c._prepare_language_query(r['prompt'],raw,use_ngrams=False,role_filler_bindings=binds,fast=True,query_preparation_mode=a.query_mode)
        c.son_column.reset_for_new_stimulus(q,initial_epistemic_drive=1.0);q=c._decoder_query(q,poles)
        q0=q.detach().cpu().clone();steps=[]
        for pos,target in enumerate((r['target'],eos)):
            prefix=[] if pos==0 else [r['target']]
            ids,scores,out,_=c._language_token_distribution(q,prefix,pos,use_tdr=True,capture_channel_norms=True)
            ledger=c.last_token_evidence_trace[-1];event=bool(ledger.get('mesh_event_available',False));assert ids==labels and scores.shape==(len(labels),) and torch.isfinite(scores).all()
            assert event==bool(loop.last_spike_nonzero)
            f=loop.last_features.detach().cpu().clone();pred=int(ids[int(scores.argmax())]) if event else None
            if acc is not None:
                observed=acc.observe(loop,target);assert observed==event
            if feature_list is not None and event:feature_list.append((f,target))
            score=scores.detach().cpu().tolist()
            target_col=ids.index(target); margin=(score[target_col]-max(score[i] for i in range(len(ids)) if i!=target_col)) if event else None
            binary=ids[max((0,1),key=lambda j:score[j])] if event and pos==0 else None
            frames=[{'tick':int(z.tick_id),'active':list(z.active_zone_ids),'zonal':int(z.spikes_by_zone.ne(0).sum()),'final_mesh_winners':int(z.mesh_final_source.ge(0).sum()) if z.mesh_final_source is not None else None} for z in out.zone_event_frames]
            steps.append({'pos':pos,'target':target,'event':event,'pred':pred,'binary_content_pred':binary,'margin':margin,'logits':score,'feature_sha':data_sha256(f),'feature_norm':float(f.norm()),'frames':frames,'feature':f.tolist() if pos==0 else None})
        out={'key':r['key'],'split':r['split'],'pair':r['pair'],'target':r['target'],'steps':steps,'query_vec':q0.tolist(),'ticks':int(c.chemistry.tick)-before}
    assert int(c.chemistry.tick)==before
    out['wall_s']=time.perf_counter()-t;return out

def free(r,cache):
    before=int(c.chemistry.tick);t=time.perf_counter()
    with c.evaluation_context(external_backup_cache=cache):
        result=c.pure_neural_generate_response(r['prompt'],max_tokens=3,beam_width=1,branch_factor=1,mesh_recovery_extra_windows=0,query_preparation_mode=a.query_mode)
        decisions=[]
        for row in c.last_token_evidence_trace:
            d=row.get('decision',{});decisions.append({'pos':row.get('position'),'event':row.get('mesh_event_available'),'selected':d.get('selected_token_id'),'committed':d.get('committed'),'surface':d.get('surface_token_ids'), 'status':d.get('status')})
        picked=[d['selected'] for d in decisions if d['committed'] and d['selected'] is not None]
        response=result['pure_weight_generated_response'];finish=result['generation_finish_reason']
        out={'key':r['key'],'split':r['split'],'pair':r['pair'],'target':r['target'],'response':response,'finish':finish,'committed_ids':picked,'decisions':decisions,'ticks':int(c.chemistry.tick)-before,'first_correct':bool(picked and picked[0]==r['target']),'exact_content':response.strip().lower()==r['target_text'],'exact_eos':picked==[r['target'],eos] and finish=='learned_eos','route':result['generation_route'],'tokens':result['generated_tokens_count']}
    assert int(c.chemistry.tick)==before;out['wall_s']=time.perf_counter()-t;return out

def summarize_teacher(rows):
    groups={}
    for split in ('train','wrapper','novel'):
        v=[x for x in rows if x['split']==split];pairs=collections.defaultdict(list)
        for x in v:pairs[x['pair']].append(x)
        qcos=[];fcos=[]
        for pair in pairs.values():
            assert len(pair)==2
            x,y=pair; qcos.append(float(torch.nn.functional.cosine_similarity(torch.tensor(x['query_vec']),torch.tensor(y['query_vec']),dim=0)))
            if x['steps'][0]['event'] and y['steps'][0]['event']:
                fcos.append(float(torch.nn.functional.cosine_similarity(torch.tensor(x['steps'][0]['feature']),torch.tensor(y['steps'][0]['feature']),dim=0)))
        groups[split]={'attempts':len(v),'content_eventful':sum(x['steps'][0]['event'] for x in v),'content_correct':sum(x['steps'][0]['pred']==x['target'] for x in v),'binary_content_correct':sum(x['steps'][0]['binary_content_pred']==x['target'] for x in v),'eos_eventful':sum(x['steps'][1]['event'] for x in v),'eos_correct':sum(x['steps'][1]['pred']==eos for x in v),'both_content_correct_pairs':sum(all(x['steps'][0]['pred']==x['target'] for x in pair) for pair in pairs.values()),'paired_scenes':len(pairs),'mean_query_cosine_within_scene':statistics.mean(qcos) if qcos else None,'mean_eventful_feature_cosine_within_scene':statistics.mean(fcos) if fcos else None,'eventful_feature_pairs':len(fcos),'mean_first_margin':statistics.mean(x['steps'][0]['margin'] for x in v if x['steps'][0]['margin'] is not None) if any(x['steps'][0]['margin'] is not None for x in v) else None,'physical_ticks':sum(x['ticks'] for x in v)}
    return groups

def summarize_free(rows):
    groups={}
    for split in ('train','wrapper','novel'):
        v=[x for x in rows if x['split']==split];pairs=collections.defaultdict(list)
        for x in v:pairs[x['pair']].append(x)
        groups[split]={'attempts':len(v),'first_eventful':sum(bool(x['committed_ids']) for x in v),'first_correct':sum(x['first_correct'] for x in v),'exact_content':sum(x['exact_content'] for x in v),'exact_content_and_eos':sum(x['exact_eos'] for x in v),'both_correct_pair':sum(all(x['exact_eos'] for x in pair) for pair in pairs.values()),'paired_scenes':len(pairs),'finish_reasons':dict(collections.Counter(x['finish'] for x in v)),'physical_ticks':sum(x['ticks'] for x in v)}
    return groups

acc=LocalProjector(loop.d_features,labels,ridge=.1,device='cpu');features=[];captured=[];baseline_free=[]
with ExternalEvaluationBackupCache() as cache:
    # Fit observations are *only* train rows. Heldout rows are evaluated but never accumulated.
    for r in all_rows:
        captured.append(teacher(r,cache,acc if r['split']=='train' else None,features if r['split']=='train' else None))
    emit({'stage':'teacher_before','rows':captured,'aggregate':summarize_teacher(captured),'cache_hits':cache.hits,'cache_misses':cache.misses,'rss_mib':rss()})
    for r in all_rows:baseline_free.append(free(r,cache))
    emit({'stage':'free_before','rows':baseline_free,'aggregate':summarize_free(baseline_free),'cache_hits':cache.hits,'cache_misses':cache.misses,'rss_mib':rss()})
restored_before=digest(c);assert restored_before==initial_state,('before state not exact',initial_state,restored_before)
assert data_sha256(loop.w_projector)==initial_w_sha
counts=acc.counts.tolist();emit({'stage':'train_support','counts':dict(zip(map(str,labels),counts)),'train_attempts':len(train)*2,'observations':sum(counts),'exact_initial_state_restored':True})
if not all(x>0 for x in counts):
    emit({'stage':'summary','fit':False,'reason':'missing native event support, no commit attempted','counts':counts});c.close();raise SystemExit(0)
acc.commit(loop);trained_sha=data_sha256(loop.w_projector);assert trained_sha!=initial_w_sha
X=torch.stack([r[0] for r in features]);targets=torch.tensor([labels.index(r[1]) for r in features]);train_fit=int((loop.decoder_input(X)@loop.w_projector.detach().cpu()).argmax(1).eq(targets).sum())
trained_state=digest(c);emit({'stage':'fit','trained_w_sha':trained_sha,'train_observed_correct':train_fit,'train_observations':len(features),'ridge':.1,'trained_state_sha':trained_state})
post_teacher=[];post_free=[]
with ExternalEvaluationBackupCache() as cache:
    for r in all_rows:post_teacher.append(teacher(r,cache))
    emit({'stage':'teacher_after','rows':post_teacher,'aggregate':summarize_teacher(post_teacher),'cache_hits':cache.hits,'cache_misses':cache.misses,'rss_mib':rss()})
    for r in all_rows:post_free.append(free(r,cache))
    emit({'stage':'free_after','rows':post_free,'aggregate':summarize_free(post_free),'cache_hits':cache.hits,'cache_misses':cache.misses,'rss_mib':rss()})
restored_after=digest(c);assert restored_after==trained_state and data_sha256(loop.w_projector)==trained_sha,('trained state not exact',trained_state,restored_after)
match_before=sum(x['steps'][0]['pred']==(y['committed_ids'][0] if y['committed_ids'] else None) for x,y in zip(captured,baseline_free));match_after=sum(x['steps'][0]['pred']==(y['committed_ids'][0] if y['committed_ids'] else None) for x,y in zip(post_teacher,post_free))
emit({'stage':'summary','fit':True,'exact_initial_and_trained_state_rollback':True,'initial_w_sha':initial_w_sha,'trained_w_sha':trained_sha,'fit_support':counts,'teacher_free_first_agreement_before':match_before,'teacher_free_first_agreement_after':match_after,'total_prompts':len(all_rows),'teacher_before':summarize_teacher(captured),'teacher_after':summarize_teacher(post_teacher),'free_before':summarize_free(baseline_free),'free_after':summarize_free(post_free),'rss_mib':rss(),'gpu_peak_mib':torch.cuda.max_memory_allocated()/2**20 if a.device=='cuda' else None,'limitations':'fresh stock native Flat with real BPE/VSA, 3 candidate tokens, frozen physiology, LocalProjector only, balanced synthetic paired scenes, teacher prefix diagnostic, actual independent greedy free rollout; not full vocabulary/G3 or semantic language competence; no production checkpoint'})
c.close()
