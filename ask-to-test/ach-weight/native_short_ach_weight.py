"""Matched disposable sensory weighting interventions on the previously fixed
short BPE A+B cumulative panel. Actual native teacher/free generation and
first feature vectors. Not a change to physiological ACh concentration.
Compare B-only local projector vs cumulative A+B sufficient statistics. Same
frozen physical owner and exclusively W fit; no biological lifelong claim.
"""
import argparse,collections,hashlib,json,random,time,inspect,textwrap,types,contextlib,gzip
from pathlib import Path
import numpy as np
import torch
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14,ExternalEvaluationBackupCache
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.cognition.language.local_projector import LocalProjector
from exact_eval_comparison import experiment
p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--device',choices=['cpu','cuda'],default='cpu');p.add_argument('--zones',type=int,default=16);p.add_argument('--width',type=int,default=1024);p.add_argument('--seed',type=int,default=71);p.add_argument('--recovery',type=int,default=1);p.add_argument('--mode',choices=['stock','unpacked_cpu','lazy_scalar','lazy_unpacked_cpu'],default='lazy_unpacked_cpu');p.add_argument('--intervention',choices=['ach3','floor3_ach3'],required=True);p.add_argument('--reference',type=Path,required=True);a=p.parse_args();torch.set_num_threads(2);random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed)
if a.device=='cuda':torch.cuda.manual_seed_all(a.seed);torch.cuda.set_per_process_memory_fraction(.60)
torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False

def emit(x):print(json.dumps(x,ensure_ascii=False,allow_nan=False),flush=True)
c=ZiwagoPureSynapticDialogueOrganismV14(root=a.assets,workers=1,cpu_threads=2,seed=a.seed,cortical_shape=(a.zones,a.width),speech_representation='coincidence',collect_telemetry=False);c.to(a.device);loop=c.spiking_language_loop
colors={'A':('red','tan'),'B':('cat','dog')};ids={s:c.encode_text(s) for colors_ in colors.values() for s in colors_};assert all(len(x)==1 for x in ids.values()) and len({x[0] for x in ids.values()})==4;ids={k:v[0] for k,v in ids.items()};eos=int(c.eos_token_id);labels=list(ids.values())+[eos];loop.ensure_tokens(labels);assert list(loop.token_ids)==labels
c.learning_enabled=False;c.life.learning_enabled=False;loop.learning_enabled=False;c.online_learning_enabled=False;c.dialogue_writes_enabled=False;c.external_online_learning_allowed=False
assert getattr(loop,'decoder_axis',None) is None
# All object/prompt templates fixed before any observation; train/heldout
# query strings disjoint. Both colors occupy every template equally.
# Unseen object pairs and dialogue wrappers, exact balanced target labels.
# Every contrast pair shares a scene; only query referent changes.
T={
'A':{
 'train': [('copy','The cloth is {word}. Name its color.'),('copy','A {word} lantern glows. Which color is it?'),
           ('relation',('The cup is red. The hat is tan. What color is the {}?',('cup','hat'))),
           ('relation',('The scarf is tan. The coat is red. Which color is the {}?',('coat','scarf')))],
 'heldout': [('copy','The glass is {word}. Which color is shown?'),
            ('relation',('The lid is red. The mat is tan. What color is the {}?',('lid','mat'))),
            ('relation',('The belt is tan. The sock is red. Report the color of the {}.',('sock','belt')))]},
'B':{
 'train': [('copy','A {word} waits at the door. Name the animal.'),('copy','The visitor sees a {word}. Which animal is it?'),
           ('relation',('The fox meets a cat. The owl meets a dog. Which animal meets the {}?',('fox','owl'))),
           ('relation',('The bear sees a dog. The wolf sees a cat. Which animal does the {} see?',('wolf','bear')))],
 'heldout': [('copy','A {word} naps under a bench. Name the animal.'),
            ('relation',('The goat meets a cat. The deer meets a dog. Which animal meets the {}?',('goat','deer'))),
            ('relation',('The duck sees a dog. The swan sees a cat. Name the animal the {} sees.',('swan','duck')))]}}
rows=[]
for fam,templates in T.items():
 for split,ts in templates.items():
  for i,(kind,t) in enumerate(ts):
   for j,word in enumerate(colors[fam]):
    q=t.format(word=word) if kind=='copy' else t[0].format(t[1][j])
    rows.append({'key':f'{fam}-{split}-{i}-{word}','family':fam,'split':split,'kind':kind,'pair':f'{fam}-{split}-{i}','prompt':q,'ids':c.encode_text(q),'color':word,'target':ids[word]})
assert len({tuple(r['ids']) for r in rows})==len(rows)
# Same native owner, only projector mutation across arm boundaries.
def digest(omit=False):return data_sha256(c.export_runtime_state(reuse_tensors=True,versions={}),omit_paths=[('spiking_language_loop','w_projector')] if omit else ())
snap=c.export_runtime_state(reuse_tensors=True,versions={});assert 'w_projector' in snap['spiking_language_loop'];del snap
initial=digest();nonW=digest(True);initial_W=data_sha256(loop.w_projector)
with gzip.open(a.reference,'rt') as f:ref=json.loads(next(f))
assert ref['initial_sha']==initial and ref['initial_nonW_sha']==nonW and ref['initial_W_sha']==initial_W and ref['rows']==rows
querymode='native'
fn=type(c).compute_clause_attractor_poles;source=textwrap.dedent(inspect.getsource(fn));needle='if len(self.decode_token(tid).strip(p_strip)) >= 4';assert source.count(needle)==1
newname='_ask_test_floor3_retention';g=fn.__globals__;assert newname not in g
try:
    exec(compile(source.replace(needle,'if len(self.decode_token(tid).strip(p_strip)) >= 3').replace('def compute_clause_attractor_poles(',f'def {newname}(',1),'<disposable floor3>', 'exec'),g);floor=types.MethodType(g[newname],c)
finally:g.pop(newname,None)
# Independently replace the length gate in native sensory weighting.
ach_fn=type(c).compute_stimulus_vec64
ach_source=textwrap.dedent(inspect.getsource(ach_fn))
ach_needle='if len(w_str) >= 4 and w_str not in stop_words:'
assert ach_source.count(ach_needle)==1
ach_name='_ask_test_ach3_stimulus';ach_g=ach_fn.__globals__;assert ach_name not in ach_g
try:
    exec(compile(ach_source.replace(ach_needle,'if len(w_str) >= 3 and w_str not in stop_words:').replace('def compute_stimulus_vec64(',f'def {ach_name}(',1),'<disposable short-BPE ACh weight>', 'exec'),ach_g);ach=types.MethodType(ach_g[ach_name],c)
finally:ach_g.pop(ach_name,None)
@contextlib.contextmanager
def intervention():
    assert 'compute_clause_attractor_poles' not in vars(c) and 'compute_stimulus_vec64' not in vars(c)
    if 'floor3' in a.intervention:c.compute_clause_attractor_poles=floor
    c.compute_stimulus_vec64=ach
    try:yield
    finally:
        del c.compute_stimulus_vec64
        if 'floor3' in a.intervention:del c.compute_clause_attractor_poles
def evidence(x):
    t=x.detach().cpu().contiguous()
    return {'sha':data_sha256(t),'shape':list(t.shape),'values':t.flatten().tolist()}
emit({'stage':'start','source_sha':'fe508f8b7cb3d53e5adfd6ba9eee9f0f45c46267','device':a.device,'seed':a.seed,'shape':[a.zones,a.width],'torch':torch.__version__,'mode':a.mode,'recovery_cap':a.recovery,'intervention':a.intervention,'querymode':querymode,'exact_reference_anchor':True,'ach_weight_predicate':ach_needle,'fallback_predicate':needle,'output_ids':ids,'eos':eos,'rows':rows,'initial_sha':initial,'initial_nonW_sha':nonW,'initial_W_sha':initial_W})

def teacher(r,cache,acc):
    before=int(c.chemistry.tick)
    with c.evaluation_context(external_backup_cache=cache),intervention():
        c.last_token_evidence_trace=[];raw=c.compute_stimulus_vec64(c.encode_text(r['prompt']));c.moe_cortex.release_fast_spike_adaptation();bind=c.role_filler_binder.extract_slot_bindings(r['prompt'])
        q,poles,_=c._prepare_language_query(r['prompt'],raw,use_ngrams=False,role_filler_bindings=bind,fast=True,query_preparation_mode=querymode);assert len(poles)==1 and not c.last_selected_ca3_pole_indices;c.son_column.reset_for_new_stimulus(q,initial_epistemic_drive=1.0);q=c._decoder_query(q,poles)
        steps=[]
        for pos,target in enumerate((r['target'],eos)):
            prefix=[] if pos==0 else [r['target']];token_ids,scores,out,_=c._language_token_distribution(q,prefix,pos,use_tdr=True,capture_channel_norms=True,mesh_recovery_extra_windows=a.recovery)
            ledger=c.last_token_evidence_trace[-1];event=bool(ledger.get('mesh_event_available',False));assert token_ids==labels and scores.shape==(len(labels),) and torch.isfinite(scores).all();assert acc.observe(loop,target)==event
            steps.append({'pos':pos,'target':target,'event':event,'pred':int(token_ids[int(scores.argmax())]) if event else None,'feature':evidence(loop.last_features),'presented':evidence(out.presented_input),'frames':[{'tick':int(f.tick_id),'active':list(f.active_zone_ids),'zonal':int(f.spikes_by_zone.ne(0).sum()),'final_mesh_winners':int(f.mesh_final_source.ge(0).sum()) if f.mesh_final_source is not None else None} for f in out.zone_event_frames]})
        result={'key':r['key'],'kind':r['kind'],'pair':r['pair'],'raw':evidence(raw),'native_pole':evidence(poles[0]),'query':evidence(q),'bindings':bind,'steps':steps,'ticks':int(c.chemistry.tick)-before}
    assert int(c.chemistry.tick)==before;return result

def free(r,cache):
    before=int(c.chemistry.tick);start=time.perf_counter()
    with c.evaluation_context(external_backup_cache=cache),intervention():
        g=c.pure_neural_generate_response(r['prompt'],max_tokens=3,beam_width=1,branch_factor=1,mesh_recovery_extra_windows=a.recovery,query_preparation_mode=querymode)
        picked=[z['decision']['selected_token_id'] for z in c.last_token_evidence_trace if z.get('decision',{}).get('committed') and z['decision'].get('selected_token_id') is not None];finish=g['generation_finish_reason'];response=g['pure_weight_generated_response'];actual_ticks=int(c.chemistry.tick)-before
        result={'key':r['key'],'family':r['family'],'split':r['split'],'kind':r['kind'],'pair':r['pair'],'target':r['target'],'response':response,'finish':finish,'committed_ids':picked,'first_correct':bool(picked and picked[0]==r['target']),'exact_eos':picked==[r['target'],eos] and finish=='learned_eos','ticks':actual_ticks}
    assert int(c.chemistry.tick)==before;result['wall_s']=time.perf_counter()-start;return result

def summarize(rr):
    out={}
    for fam in ('A','B'):
        for split in ('train','heldout'):
            ls=[r for r in rr if r['family']==fam and r['split']==split]
            out[fam+'_'+split]={'attempts':len(ls),'first_correct':sum(r['first_correct'] for r in ls),'exact_eos':sum(r['exact_eos'] for r in ls),'finish':dict(collections.Counter(r['finish'] for r in ls)),'ticks':sum(r['ticks'] for r in ls),'by_kind':{kind:{'n':sum(r['kind']==kind for r in ls),'first':sum(r['kind']==kind and r['first_correct'] for r in ls),'exact':sum(r['kind']==kind and r['exact_eos'] for r in ls)} for kind in ('copy','relation')},'relation_pairs_both_exact':sum(all(r['exact_eos'] for r in ls if r['pair']==pair) for pair in {r['pair'] for r in ls if r['kind']=='relation'})}
    return out

def panel(stage,prompts):
    before=digest();rr=[]
    with ExternalEvaluationBackupCache() as cache:
        for r in prompts:rr.append(free(r,cache))
        hit,miss=cache.hits,cache.misses
    after=digest();assert after==before and digest(True)==nonW
    d={'stage':stage,'rows':rr,'aggregate':summarize(rr),'state_sha':after,'exact_restore':True,'cache_hits':hit,'cache_misses':miss};emit(d);return d

def capture(fam):
    before=digest();acc=LocalProjector(loop.d_features,labels,ridge=.1,device='cpu');rr=[]
    with ExternalEvaluationBackupCache() as cache:
        for r in rows:
            if r['family']==fam and r['split']=='train':rr.append(teacher(r,cache,acc))
    assert digest()==before and digest(True)==nonW
    support={int(k):int(v) for k,v in zip(labels,acc.counts.tolist())};emit({'stage':'capture_'+fam,'support':support,'rows':rr,'exact_restore':True})
    assert all(support[ids[x]]>0 for x in colors[fam]) and support[eos]>0,('missing native train support',fam,support)
    return acc

# Same A->B teaching/W sequence as the previous stock full retention.
# Omit before/after-A/B-only test panels; they previously verified exact rollback.
with experiment(a.mode):
    A=[r for r in rows if r['family']=='A'];B=[r for r in rows if r['family']=='B']
    aa=capture('A');aa.commit(loop,require_full_support=False);assert digest(True)==nonW
    b=capture('B');b.commit(loop,require_full_support=False);assert digest(True)==nonW
    joined=LocalProjector(loop.d_features,labels,ridge=.1,device='cpu');joined.gram.copy_(aa.gram+b.gram);joined.cross.copy_(aa.cross+b.cross);joined.counts.copy_(aa.counts+b.counts);joined.commit(loop);assert digest(True)==nonW
    cum=panel('A_plus_B_statistics',A+B)
    emit({'stage':'summary','intervention':a.intervention,'cumulative':cum['aggregate'],'all_nonW_state_unchanged':digest(True)==nonW,'scope':'Matched short-token sensory weight threshold only or threshold + CA3 floor3; same two native event-capture families and exact reference initial owner, same frozen non-W state, same native free greedy learned EOS, paired against prior cumulative baselines; not physiological ACh concentration, whole organism retention or context mastery'})
c.close()
