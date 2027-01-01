"""Fresh actual physical source DHT rank fork from fixed native training."""
from pathlib import Path
import argparse,json,random,tempfile,shutil,time,hashlib,traceback
import numpy as np
import torch
import panel as rp
from shared_pins import PINNED
from shared_stable_bridge import StableBridge,render
from native_flat_scope import require,pin
from relation_acquisition import Experiment,EOS
from native_dht_physical_audit import audit
from live_dht_shadow import LiveDHTShadow
from native_dht_source_witness import DHTSourceWitness
from bpe_input import BPECodec
from local_margin_credit import CreditPolicy
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14
from ziwago.app.data import TokenizedDialogPair

def run(seed,assets,out,shape,position_extension=False,strict_extension=False,predecision_extension=False,position_teaching=False,transition_shadow=False):
 random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);start=time.monotonic();codec=BPECodec(assets);pins={p:hashlib.sha256((Path(rp.__file__).parent/p).read_bytes()).hexdigest()for p in PINNED};require(pins==PINNED,'shared source pins')
 panel={q.source_id:q for q in rp.source_panel()};truth=rp.teacher_inventory(rp.source_panel(),rp.observed_facts());train=tuple(s for s,q in panel.items()if q.split=='train');held=tuple(s for s,q in panel.items()if q.split=='held_wrapper');require(all(truth[s]['status']=='known'for s in train+held),'source-known fixed DHT fixture')
 report=dict(status='in_progress',seed=seed,shape=shape,source_pins=pins,train=train,held=held,lessons=[])
 def save():p=out.with_suffix('.tmp');p.write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n');p.replace(out)
 save()
 with tempfile.TemporaryDirectory(prefix='orange-hdc-live-dht-')as tmp:
  d=Path(tmp);target=d/'data'/'gpt2';target.mkdir(parents=True)
  for n in ('vocab.json','merges.txt'):shutil.copyfile(assets/n,target/n)
  core=ZiwagoPureSynapticDialogueOrganismV14(root=d,workers=1,cpu_threads=1,seed=seed,cortical_shape=tuple(shape),speech_representation='coincidence',collect_telemetry=False)
  try:
   core.life.cfg.language_full_window=True;core.life.cfg.ticks_per_token=3;core.apical_feedback_enabled=True;core.use_ngrams=False;loop=core.spiking_language_loop;loop.ensure_tokens(tuple(sorted(core._id_to_token_raw)));require(len(loop.token_ids)==50257,'full vocab');loop.representation_updates_enabled=False;loop.mesh_synapse_updates_enabled=False
   require(getattr(getattr(core.life,'hippo',None),'episodic',None)is not None,'actual native hippocampus available')
   for s in train+held:
    q=panel[s];answer=truth[s]['response'];ids=core.encode_text(q.prompt);t=core.encode_text(answer);require(tuple(ids)==codec.tokens(q.raw)[0]and len(t)==1 and answer.encode()not in q.raw and t[0]not in ids,'observed source/target separation')
   initial=core.export_runtime_state();root=data_sha256(initial);report['root_sha']=root;bridge=StableBridge(core,'context');ex=Experiment(core,bridge,panel,truth,report,save);policy=CreditPolicy('waterfill',cap=256)
   compact_shadow=None
   if transition_shadow:
    from actual_transition_shadow import ActualTransitionBase
    try:
     compact_shadow=ActualTransitionBase(core);report['transition_shadow_initial']=dict(base_sha=compact_shadow.base_sha,original_W_sha=compact_shadow.original_W_sha,root=root)
    except (ValueError,RuntimeError,TypeError,AttributeError)as e:report['transition_shadow_initial']=dict(status='refused',reason=str(e))
   save()
   try:
    for i,sid in enumerate(train,1):
     q=panel[sid];before=core.chemistry.tick;mark=len(policy.receipts)
     observe=DHTSourceWitness(core,bridge)
     with observe.scope(),policy.scope(loop,EOS):
      with bridge.scope(sid,writing=True,route='source_fallback',source_policy='source_only',writer_source='native')as call:
       w=core.train_wave_with_neuromodulator_reward([TokenizedDialogPair('research:orange-hdc-physical-dht',core.encode_text(q.prompt),core.encode_text(truth[sid]['response']))],wave_idx=i,training_modules=['dendritic','spiking','hippocampus'])
     require(len(w['pair_training_statuses'])==1 and len(call.writes)==1,'actual shared writer and hippocampal teacher');ep=core.life.hippo.episodic;report['lessons'].append(dict(sid=sid,ticks=core.chemistry.tick-before,native_status=w['pair_training_statuses'][0],actual_store_attempts=w['hippocampal_episode_store_attempts'],actual_stores=w['hippocampal_episodes_trained'],actual_source_write_witnesses=observe.rows,resident_count=len(ep.vsa_dht.episodes_vsa),credit=policy.receipts[mark:],**render(call)));save();print(seed,i,sid,'DHT',len(ep.vsa_dht.episodes_vsa),flush=True)
    report['stored_address_audit']=audit(core);save()
    from native_source_dht_return import SourceDHTReturn
    witnesses=[z for l in report['lessons']for z in l['actual_source_write_witnesses']if z.get('status')=='witnessed_historical_write']
    require(len(witnesses)==24,'fixed actual source-witnessed roster')
    chosen=(train[0],train[2],train[12],train[14],held[0],held[6])
    report['panel']=chosen;report['arms']={};save()
    trained=core.export_runtime_state();trained_hash=data_sha256(trained)
    arms=(('stock','stock',False,False),('cue_control','stock',True,False),('cue_token_stock','stock',True,True),('cue_token_raw','raw',True,True),('cue_token_bound','bound',True,True))
    if position_extension:arms+=(('cue_token_position_shadow','bound',True,True),('cue_token_position','bound',True,True))
    if strict_extension:arms+=(('cue_token_strict','strict',True,True),)
    if predecision_extension:arms+=(('cue_token_predecision','bound',True,True),)
    for name,mode,warm,events in arms:
     ex.restore(trained,trained_hash);adapter=SourceDHTReturn(core,bridge,witnesses,mode,warm,events,predecision=name=='cue_token_predecision')
     if 'historical_address_roster' not in report:report['historical_address_roster']=[dict(episode_id=e,**v)for e,v in adapter.roster.items()];report['geometry']=adapter.geom;save()
     position_trace=None
     if name in ('cue_token_position_shadow','cue_token_position'):
      from native_position_vote_scope import PositionVoteScope
      position=PositionVoteScope(adapter,name=='cue_token_position')
      with adapter.scope(),position.scope():values=ex.evaluate(chosen,features_for=chosen if position_teaching else (),max_tokens=3)
      position_trace=position.rows
     else:
      with adapter.scope():values=ex.evaluate(chosen,features_for=chosen if position_teaching else (),max_tokens=3)
     require(pin(core)==trained_hash,'exact trained root after actual read arm')
     report['arms'][name]=dict(evaluations=values,correct=sum(r['correct']for r in values.values()),preconditions=adapter.preconditions,actual_retrieval=adapter.rows,actual_vote_trace=adapter.vote_rows,actual_mesh_recall_trace=adapter.mesh_rows,root_restored=True)
     if position_trace is not None:report['arms'][name]['position_trace']=position_trace
     if name=='cue_token_position_shadow':
      baseline=report['arms']['cue_token_bound'];require(baseline['evaluations']==values and baseline['actual_retrieval']==adapter.rows and baseline['actual_vote_trace']==adapter.vote_rows and baseline['actual_mesh_recall_trace']==adapter.mesh_rows,'exact native bound position-observer parity')
      report['position_shadow_exact']=True
     save();print(seed,name,report['arms'][name]['correct'],len(adapter.rows),flush=True)
    if compact_shadow is not None:
     report['transition_shadow_trained']={}
     for n in ('cue_token_bound','cue_token_position'):
      if n not in report['arms']:continue
      try:report['transition_shadow_trained'][n]=compact_shadow.audit(report['arms'][n]['evaluations'])
      except (ValueError,RuntimeError,TypeError,AttributeError,KeyError)as e:report['transition_shadow_trained'][n]=dict(status='refused',reason=str(e),no_native_return=True)
     require(pin(core)==trained_hash,'passive native compact score shadow leaves owner exact');save()
    neg=tuple(q.source_id for q in panel.values()if q.split=='negative'and q.operation=='partner')[:2]
    ex.teacher={**truth,**{sid:{'response':'unknown'}for sid in neg}}
    ex.restore(trained,trained_hash);adapter=SourceDHTReturn(core,bridge,witnesses,'bound',True,True)
    with adapter.scope():report['negative']=ex.evaluate(neg,max_tokens=3)
    report['negative_retrieval']=adapter.rows;report['negative_vote_trace']=adapter.vote_rows;report['negative_mesh_recall_trace']=adapter.mesh_rows;report['negative_preconditions']=adapter.preconditions;require(pin(core)==trained_hash,'exact negative actual read root')
    if position_extension:
     from native_position_vote_scope import PositionVoteScope
     ex.restore(trained,trained_hash);adapter=SourceDHTReturn(core,bridge,witnesses,'bound',True,True);position=PositionVoteScope(adapter,True)
     with adapter.scope(),position.scope():report['negative_position']=ex.evaluate(neg,max_tokens=3)
     report['negative_position_trace']=position.rows
     require(report['negative_position']==report['negative'] and all(z['status']!='qualified_position_return'for z in position.rows) and pin(core)==trained_hash,'exact unknown/negative original native path; no positional authority')
    if strict_extension:
     ex.restore(trained,trained_hash);adapter=SourceDHTReturn(core,bridge,witnesses,'strict',True,True)
     with adapter.scope():report['negative_strict']=ex.evaluate(neg,max_tokens=3)
     report['negative_strict_retrieval']=adapter.rows
     require(report['negative_strict']==report['negative'] and all(not z['research_override']for z in adapter.rows) and pin(core)==trained_hash,'exact unknown/negative original strict path; no authority')
    if predecision_extension:
     ex.restore(trained,trained_hash);adapter=SourceDHTReturn(core,bridge,witnesses,'bound',True,True,predecision=True)
     with adapter.scope():report['negative_predecision']=ex.evaluate(neg,max_tokens=3)
     report['negative_predecision_preconditions']=adapter.preconditions
     require(report['negative_predecision']==report['negative']and all(z['dose']==0 and not z['qualified']for z in adapter.preconditions)and pin(core)==trained_hash,'exact unknown/negative original prep path; no authority')
    if position_teaching:
     require(position_extension,'original exact position observation required before teacher fork')
     from source_position_teaching import run as position_teach
     ex.teacher=truth
     report['post_position_teaching']=position_teach(core,bridge,ex,witnesses,report,save,compact_shadow)
     require(pin(core)==trained_hash,'exact original owner after optional position teacher')
    if seed==13603:
     ex.teacher=truth
     try:
      from source_dht_context_teaching import run as context_teach
      report['post_original_context_teaching']=context_teach(core,bridge,ex,witnesses,chosen,report['arms'])
     except (ValueError,RuntimeError,TypeError,KeyError,AttributeError) as e:
      report['post_original_context_teaching']=dict(status='refused_or_failed',reason=str(e))
     require(pin(core)==trained_hash,'exact trained owner after optional context teaching')
    report['status']='complete';save()
   except BaseException as e:report['failure']=dict(kind=type(e).__name__,reason=str(e),traceback=traceback.format_exc());save();raise
   finally:bridge.close();ex.restore(initial,root);report['root_restored']=True;report['seconds']=time.monotonic()-start;save()
  finally:core.close()
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--seed',type=int,required=True);p.add_argument('--shape',type=int,nargs=2,default=(4,256));p.add_argument('--position-extension',action='store_true');p.add_argument('--strict-slot-extension',action='store_true');p.add_argument('--predecision-extension',action='store_true');p.add_argument('--position-teaching-extension',action='store_true');p.add_argument('--transition-shadow',action='store_true');a=p.parse_args();torch.set_num_threads(1);run(a.seed,a.assets,a.out,tuple(a.shape),a.position_extension,a.strict_slot_extension,a.predecision_extension,a.position_teaching_extension,a.transition_shadow)
