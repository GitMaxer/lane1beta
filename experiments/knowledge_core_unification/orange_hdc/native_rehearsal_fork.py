"""Prospective actual Orange HDC identity × balanced awake rehearsal fork."""
from pathlib import Path
import argparse,random,json,time,tempfile,shutil,hashlib,traceback,copy,resource
import numpy as np
import torch
import panel as rp
from shared_pins import PINNED
from shared_stable_bridge import StableBridge
from native_flat_scope import require,pin,t_sha
from relation_acquisition import Experiment,A,AH,B,BH,strict
from bpe_input import BPECodec
from native_identity_map import NativeIdentityMAP
from bridge_checkpoint import BridgeCheckpoint,side_digest
from native_rehearsal_capture import CaptureCredit,current_source,freeze
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14
MODES=('full','shortlist','risk','random')

def run(seed,assets,out,shape):
 random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);start=time.monotonic();codec=BPECodec(assets);pins={p:hashlib.sha256((Path(rp.__file__).parent/p).read_bytes()).hexdigest()for p in PINNED};require(pins==PINNED,'shared exact source pins');panel={q.source_id:q for q in rp.source_panel()};truth=rp.teacher_inventory(rp.source_panel(),rp.observed_facts());report=dict(status='in_progress',seed=seed,shape=shape,source_pins=pins,A=A,AH=AH,B=B,BH=BH,lessons=[],evaluations={},arms={})
 def save():p=out.with_suffix('.tmp');p.write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n');p.replace(out)
 def limit():require(time.monotonic()-start<3500 and resource.getrusage(resource.RUSAGE_SELF).ru_maxrss<=3500000,'bounded native owner time/RSS')
 save()
 with tempfile.TemporaryDirectory(prefix='orange-hdc-source-rehearsal-')as tmp:
  d=Path(tmp);target=d/'data'/'gpt2';target.mkdir(parents=True)
  for n in ('vocab.json','merges.txt'):shutil.copyfile(assets/n,target/n)
  core=ZiwagoPureSynapticDialogueOrganismV14(root=d,workers=1,cpu_threads=1,seed=seed,cortical_shape=tuple(shape),speech_representation='coincidence',collect_telemetry=False)
  try:
   core.life.cfg.language_full_window=True;core.life.cfg.ticks_per_token=3;core.apical_feedback_enabled=True;core.use_ngrams=False;loop=core.spiking_language_loop;loop.ensure_tokens(tuple(sorted(core._id_to_token_raw)));require(tuple(loop.token_ids)==tuple(range(50257)),'exact full native token order');loop.representation_updates_enabled=False;loop.mesh_synapse_updates_enabled=False
   for sid in A+AH+B+BH:
    q=panel[sid];ids=core.encode_text(q.prompt);answer=truth[sid]['response'];t=core.encode_text(answer);require(tuple(ids)==codec.tokens(q.raw)[0]and len(t)==1 and answer.encode()not in q.raw and t[0]not in ids,'teacher absent from actual observed source')
   initial=core.export_runtime_state();root=data_sha256(initial);report['root_sha']=root;bridge=StableBridge(core,'context');ex=Experiment(core,bridge,panel,truth,report,save);policy=CaptureCredit();rec={};source_pins={};map0=NativeIdentityMAP(core,bridge,'identity_context');save()
   def teach(sid,label,wave,last=False):
    limit();p0=len(policy.captured);policy.capture_on=last;s0=current_source(bridge,sid)if last else None;row=ex.teach(sid,len(report['lessons'])+1,policy);row.update(phase=label,wave=wave);report['lessons'].append(row)
    if last:
     p=policy.captured[p0:];require(current_source(bridge,sid)==s0 and len(row['writes'])==1 and row['writes'][0]['trace_event']in bridge.tracebank._events,'actual current captured source trace');ev=bridge.tracebank._events[row['writes'][0]['trace_event']];require(ev.cue is bridge.declarations[sid]and ev.row==row['writes'][0]['row']and ev.annotation_id.startswith(sid+':actual:'),'actual source trace identity');rec[sid]=p;source_pins[sid]=s0
    save()
   def negatives():
    neg=tuple(q.source_id for q in panel.values()if q.split=='negative'and q.operation=='partner');old=ex.teacher;ex.teacher={**truth,**{sid:{'response':'unknown'}for sid in neg}}
    try:return ex.evaluate(neg,max_tokens=3)
    finally:ex.teacher=old
   try:
    with map0.scope():
     for wave in range(1,7):
      for sid in A:teach(sid,'A',wave,wave==6)
      if wave in(2,4,6):report['evaluations']['A'+str(wave)]=ex.evaluate(A+AH,features_for=A);save()
     a6=report['evaluations']['A6'];report['A_gate']=sum(a6[s]['correct']for s in A+AH);save()
     if report['A_gate']!=6:report.update(status='complete',qualification='NO_A_GATE');save();return
     for wave in range(1,4):
      for sid in B:teach(sid,'B',wave,wave==3)
     if len(rec)!=8 or any(not x or x[0]['target_col']==50256 or len(x)>2 or (len(x)==2 and x[1]['target_col']!=50256)for x in rec.values()) or any(sum(len(rec[s])==2 and int(s.split('-')[1])==ctx for s in rec)<2 for ctx in(0,1)):
      report.update(status='complete',qualification='MISSING_ACTUAL_SCORED_SOURCE_POSITIONS',counts={s:len(x)for s,x in rec.items()});save();return
     policy.capture_on=False;require(all(current_source(bridge,s)==source_pins[s]for s in A+B),'captured source receipts remain current');source_pins={s:current_source(bridge,s)for s in A+B};anchor=pin(core);side=side_digest(bridge);selection=freeze(loop.w_projector,{s:rec[s]for s in A+B},source_pins,{s:int(s.split('-')[1])for s in A+B},seed);require(pin(core)==anchor and side_digest(bridge)==side and all(current_source(bridge,s)==source_pins[s]for s in source_pins),'frozen selection mutated owner/source');report['selection']=selection;report['selection_before_held_B']=True;save();report['evaluations']['B3']=ex.evaluate(A+AH+B+BH,features_for=A+B);report['negative_baseline']=negatives();save()
    cp=BridgeCheckpoint(core,bridge);report['fork_root']=dict(owner_sha=cp.owner,sidecar_sha=cp.side,bank_sha=cp.bank,trace_sha=cp.trace);b3=report['evaluations']['B3']
    for mode in MODES:
     limit();require(cp.restore()==report['fork_root'],'exact common B owner fork');p=copy.deepcopy(policy);p.capture_on=False;p.captured=[];m=NativeIdentityMAP(core,bridge,'identity_context');chosen=selection[mode]['chosen']if mode in('full','shortlist')else selection[mode];require(len(chosen)==len(set(chosen))==4 and all(sum(s.startswith(f'train-{ctx}-')for s in chosen)==2 for ctx in(0,1)),'balanced frozen source quota');arm=dict(chosen=chosen,lessons=[]);report['arms'][mode]=arm
     with m.scope():
      for sid in chosen:
       require(current_source(bridge,sid)==source_pins[sid],'current qualified source rehearsal');l=ex.teach(sid,len(report['lessons'])+len(arm['lessons'])+1,p);require(current_source(bridge,sid)==source_pins[sid],'current receipt after actual rehearsal');arm['lessons'].append(l);save()
      z=ex.evaluate(A+AH+B+BH,features_for=A+B);arm['final']=z;arm['negative']=negatives();save()
     arm['outcome']=dict(A=sum(z[s]['correct']for s in A+AH),B=sum(z[s]['correct']for s in B+BH),A_retained=sum(a6[s]['correct']and z[s]['correct']for s in A+AH),B_previous_retained=sum(b3[s]['correct']and z[s]['correct']for s in B+BH),old_recovered=sum(not b3[s]['correct']and z[s]['correct']for s in A+AH),new_recovered=sum(not b3[s]['correct']and z[s]['correct']for s in B+BH),ticks=sum(l['ticks']for l in arm['lessons']),actual_norm=sum(float(c['local']['applied_norm'])for l in arm['lessons']for c in l['credit']if c.get('local')is not None));arm['fork_restored']=cp.restore();require(arm['fork_restored']==report['fork_root'],'exact common B restored');save();print(seed,mode,arm['outcome'],flush=True)
    ticks=[a['outcome']['ticks']for a in report['arms'].values()];norm=[a['outcome']['actual_norm']for a in report['arms'].values()];report['matched_ticks']=len(set(ticks))==1;report['actual_norm_max_relative_diff']=(max(norm)-min(norm))/max(max(norm),1e-30);report['dose_matched']=report['matched_ticks']and report['actual_norm_max_relative_diff']<=.10;report.update(status='complete',qualification='OBSERVED_FORK');save()
   except BaseException as e:report['failure']=dict(kind=type(e).__name__,reason=str(e),traceback=traceback.format_exc());save();raise
   finally:bridge.close();ex.restore(initial,root);report['root_restored']=True;report['seconds']=time.monotonic()-start;report['peak_rss_kib']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss;save()
  finally:core.close()
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--seed',type=int,choices=(9501,9503),required=True);p.add_argument('--shape',type=int,nargs=2,default=(4,256));a=p.parse_args();torch.set_num_threads(1);run(a.seed,a.assets,a.out,tuple(a.shape))
