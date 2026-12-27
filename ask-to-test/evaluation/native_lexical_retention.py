"""Fresh native Flat, real BPE, 5 output candidates; establish a bounded lexical
copy skill before assessing retention. A then B actual native event captures.
Compare B-only local projector vs cumulative A+B sufficient statistics. Same
frozen physical owner and exclusively W fit; no biological lifelong claim.
"""
import argparse,collections,hashlib,json,random,time
from pathlib import Path
import numpy as np
import torch
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14,ExternalEvaluationBackupCache
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.cognition.language.local_projector import LocalProjector
from exact_eval_comparison import experiment
p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--device',choices=['cpu','cuda'],default='cpu');p.add_argument('--zones',type=int,default=16);p.add_argument('--width',type=int,default=1024);p.add_argument('--seed',type=int,default=71);p.add_argument('--recovery',type=int,default=1);p.add_argument('--mode',choices=['stock','unpacked_cpu','batch_cuda'],default='unpacked_cpu');a=p.parse_args();torch.set_num_threads(2);random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed)
if a.device=='cuda':torch.cuda.manual_seed_all(a.seed);torch.cuda.set_per_process_memory_fraction(.60)
torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False

def emit(x):print(json.dumps(x,ensure_ascii=False,allow_nan=False),flush=True)
c=ZiwagoPureSynapticDialogueOrganismV14(root=a.assets,workers=1,cpu_threads=2,seed=a.seed,cortical_shape=(a.zones,a.width),speech_representation='coincidence',collect_telemetry=False);c.to(a.device);loop=c.spiking_language_loop
colors={'A':('green','yellow'),'B':('orange','purple')};ids={s:c.encode_text(s) for colors_ in colors.values() for s in colors_};assert all(len(x)==1 for x in ids.values()) and len({x[0] for x in ids.values()})==4;ids={k:v[0] for k,v in ids.items()};eos=int(c.eos_token_id);labels=list(ids.values())+[eos];loop.ensure_tokens(labels);assert list(loop.token_ids)==labels
c.learning_enabled=False;c.life.learning_enabled=False;loop.learning_enabled=False;c.online_learning_enabled=False;c.dialogue_writes_enabled=False;c.external_online_learning_allowed=False
assert getattr(loop,'decoder_axis',None) is None
# All object/prompt templates fixed before any observation; train/heldout
# query strings disjoint. Both colors occupy every template equally.
T={'A':{'train':['The cloth is {color}. Name its color.','A {color} lantern glows. Which color is it?','The paint is {color}. Report the color.'], 'heldout':['A {color} ribbon flutters. State its color.','The glass is {color}. Which color is shown?']},'B':{'train':['The bead is {color}. Name its color.','A {color} banner hangs. Which color is it?','The tile is {color}. Report the color.'],'heldout':['A {color} kite flies. State its color.','The shell is {color}. Which color is shown?']}}
rows=[]
for fam,templates in T.items():
 for split,ts in templates.items():
  for i,t in enumerate(ts):
   for color in colors[fam]:
    q=t.format(color=color);rows.append({'key':f'{fam}-{split}-{i}-{color}','family':fam,'split':split,'prompt':q,'ids':c.encode_text(q),'color':color,'target':ids[color]})
assert len({tuple(r['ids']) for r in rows})==len(rows)
# Same native owner, only projector mutation across arm boundaries.
def digest(omit=False):return data_sha256(c.export_runtime_state(reuse_tensors=True,versions={}),omit_paths=[('spiking_language_loop','w_projector')] if omit else ())
snap=c.export_runtime_state(reuse_tensors=True,versions={});assert 'w_projector' in snap['spiking_language_loop'];del snap
initial=digest();nonW=digest(True);initial_W=data_sha256(loop.w_projector);emit({'stage':'start','source_sha':'cad6c5d7aba3f75a7682516649ec79fb3de0924f','device':a.device,'seed':a.seed,'shape':[a.zones,a.width],'torch':torch.__version__,'mode':a.mode,'recovery_cap':a.recovery,'output_ids':ids,'eos':eos,'rows':rows,'initial_sha':initial,'initial_nonW_sha':nonW,'initial_W_sha':initial_W})

def teacher(r,cache,acc):
    before=int(c.chemistry.tick)
    with c.evaluation_context(external_backup_cache=cache):
        c.last_token_evidence_trace=[];raw=c.compute_stimulus_vec64(c.encode_text(r['prompt']));c.moe_cortex.release_fast_spike_adaptation();bind=c.role_filler_binder.extract_slot_bindings(r['prompt'])
        q,poles,_=c._prepare_language_query(r['prompt'],raw,use_ngrams=False,role_filler_bindings=bind,fast=True);c.son_column.reset_for_new_stimulus(q,initial_epistemic_drive=1.0);q=c._decoder_query(q,poles)
        steps=[]
        for pos,target in enumerate((r['target'],eos)):
            prefix=[] if pos==0 else [r['target']];token_ids,scores,out,_=c._language_token_distribution(q,prefix,pos,use_tdr=True,capture_channel_norms=True,mesh_recovery_extra_windows=a.recovery)
            ledger=c.last_token_evidence_trace[-1];event=bool(ledger.get('mesh_event_available',False));assert token_ids==labels and scores.shape==(len(labels),) and torch.isfinite(scores).all();assert acc.observe(loop,target)==event
            steps.append({'pos':pos,'target':target,'event':event,'pred':int(token_ids[int(scores.argmax())]) if event else None,'frames':[{'tick':int(f.tick_id),'active':list(f.active_zone_ids),'zonal':int(f.spikes_by_zone.ne(0).sum()),'final_mesh_winners':int(f.mesh_final_source.ge(0).sum()) if f.mesh_final_source is not None else None} for f in out.zone_event_frames]})
        result={'key':r['key'],'steps':steps,'ticks':int(c.chemistry.tick)-before}
    assert int(c.chemistry.tick)==before;return result

def free(r,cache):
    before=int(c.chemistry.tick);start=time.perf_counter()
    with c.evaluation_context(external_backup_cache=cache):
        g=c.pure_neural_generate_response(r['prompt'],max_tokens=3,beam_width=1,branch_factor=1,mesh_recovery_extra_windows=a.recovery)
        picked=[z['decision']['selected_token_id'] for z in c.last_token_evidence_trace if z.get('decision',{}).get('committed') and z['decision'].get('selected_token_id') is not None];finish=g['generation_finish_reason'];response=g['pure_weight_generated_response'];actual_ticks=int(c.chemistry.tick)-before
        result={'key':r['key'],'family':r['family'],'split':r['split'],'target':r['target'],'response':response,'finish':finish,'committed_ids':picked,'first_correct':bool(picked and picked[0]==r['target']),'exact_eos':picked==[r['target'],eos] and finish=='learned_eos','ticks':actual_ticks}
    assert int(c.chemistry.tick)==before;result['wall_s']=time.perf_counter()-start;return result

def summarize(rr):
    out={}
    for fam in ('A','B'):
        for split in ('train','heldout'):
            ls=[r for r in rr if r['family']==fam and r['split']==split]
            out[fam+'_'+split]={'attempts':len(ls),'first_correct':sum(r['first_correct'] for r in ls),'exact_eos':sum(r['exact_eos'] for r in ls),'finish':dict(collections.Counter(r['finish'] for r in ls)),'ticks':sum(r['ticks'] for r in ls)}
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

with experiment(a.mode):
    A=[r for r in rows if r['family']=='A'];B=[r for r in rows if r['family']=='B'];panel('untrained_A',A)
    aa=capture('A');aa.commit(loop,require_full_support=False);assert digest(True)==nonW;Afit=panel('after_A',A)
    b=capture('B');b.commit(loop,require_full_support=False);assert digest(True)==nonW;Bonly=panel('B_only',A+B)
    joined=LocalProjector(loop.d_features,labels,ridge=.1,device='cpu');joined.gram.copy_(aa.gram+b.gram);joined.cross.copy_(aa.cross+b.cross);joined.counts.copy_(aa.counts+b.counts);joined.commit(loop);assert digest(True)==nonW;cum=panel('A_plus_B_statistics',A+B)
    ref={r['key']:r for r in Afit['rows'] if r['exact_eos']};ret={}
    for stage in (Bonly,cum):
        by={r['key']:r for r in stage['rows']};ret[stage['stage']]={split:{'acquired_A_exact':sum(x['split']==split for x in ref.values()),'retained_exact':sum(x['split']==split and by[k]['exact_eos'] for k,x in ref.items())} for split in ('train','heldout')}
    emit({'stage':'summary','A':Afit['aggregate'],'B_only':Bonly['aggregate'],'cumulative':cum['aggregate'],'protected_A_retention':ret,'all_nonW_state_unchanged':digest(True)==nonW,'scope':'local-projector retained sufficient statistics only; constrained lexical selection on public original text, native free greedy generation and learned EOS, fresh stock physiological owner restored; not generalized language or biological retention'})
c.close()
