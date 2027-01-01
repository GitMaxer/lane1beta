"""Common-A source identity × actual phase + full-vocab margin slabs."""
from pathlib import Path
from receipt_serialization import equal as receipt_equal
import argparse,random,json,time,tempfile,shutil,hashlib,traceback,copy,resource
import numpy as np
import torch
import panel as rp
from shared_pins import PINNED
from shared_stable_bridge import StableBridge
from native_flat_scope import require,pin
from relation_acquisition import Experiment,A,AH,B,BH,strict
from bpe_input import BPECodec
from local_margin_credit import CreditPolicy
from native_identity_map import NativeIdentityMAP,ANCHOR
from bridge_checkpoint import BridgeCheckpoint,side_digest
from phase_slab_credit import PhaseSlabCredit,MODES
from native_flat_scope import t_sha
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14

def run(seed,assets,out,waves,b_waves,shape,reference=None):
 random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);start=time.monotonic();codec=BPECodec(assets)
 pins={p:hashlib.sha256((Path(rp.__file__).parent/p).read_bytes()).hexdigest()for p in PINNED};require(pins==PINNED,'shared source pins')
 panel={q.source_id:q for q in rp.source_panel()};truth=rp.teacher_inventory(rp.source_panel(),rp.observed_facts());require(all(panel[s].cue.literal==ANCHOR for s in A+AH),'exact common A literal anchor');other={panel[s].cue.literal for s in B+BH};require(len(other)==1 and ANCHOR not in other,'new observed B source identity');other=next(iter(other))
 report=dict(status='in_progress',seed=seed,shape=shape,source_pins=pins,A=A,AH=AH,B=B,BH=BH,waves=waves,b_waves=b_waves,anchor=ANCHOR,new_identity=other,A_lessons=[],A_evaluations={},B_arms={})
 def limit():require(time.monotonic()-start<3500 and resource.getrusage(resource.RUSAGE_SELF).ru_maxrss<=3500000,'bounded actual owner')
 def save():p=out.with_suffix('.tmp');p.write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n');p.replace(out)
 save()
 with tempfile.TemporaryDirectory(prefix='orange-hdc-identity-fork-')as tmp:
  d=Path(tmp);target=d/'data'/'gpt2';target.mkdir(parents=True)
  for n in ('vocab.json','merges.txt'):shutil.copyfile(assets/n,target/n)
  core=ZiwagoPureSynapticDialogueOrganismV14(root=d,workers=1,cpu_threads=1,seed=seed,cortical_shape=tuple(shape),speech_representation='coincidence',collect_telemetry=False)
  try:
   core.life.cfg.language_full_window=True;core.life.cfg.ticks_per_token=3;core.apical_feedback_enabled=True;core.use_ngrams=False;loop=core.spiking_language_loop;loop.ensure_tokens(tuple(sorted(core._id_to_token_raw)));require(len(loop.token_ids)==50257,'full vocab');loop.representation_updates_enabled=False;loop.mesh_synapse_updates_enabled=False
   for sid in (*A,*AH,*B,*BH):
    q=panel[sid];ids=core.encode_text(q.prompt);answer=truth[sid]['response'];t=core.encode_text(answer);require(tuple(ids)==codec.tokens(q.raw)[0]and len(t)==1 and answer.encode()not in q.raw and t[0]not in ids,'teacher absent from actual observed source')
   initial=core.export_runtime_state();root=data_sha256(initial);report['root_sha']=root;bridge=StableBridge(core,'context');ex=Experiment(core,bridge,panel,truth,report,save);policy=CreditPolicy('waterfill',cap=256);m=NativeIdentityMAP(core,bridge,'context_only');save()
   try:
    with m.scope():
     report['A_evaluations']['0']=ex.evaluate(A+AH+B+BH,features_for=A+AH+B+BH);save()
     for wave in range(1,waves+1):
      for sid in A:
       limit();row=ex.teach(sid,len(report['A_lessons'])+1,policy);row.update(phase='A',wave=wave);report['A_lessons'].append(row);save()
      if wave==waves or wave%2==0:
       result=ex.evaluate(A+AH+B+BH,features_for=A+AH+B+BH);report['A_evaluations']['A'+str(wave)]=result;save();print(seed,'common A',wave,strict(result),flush=True)
    report['A_map_receipts']=m.summary;last=report['A_evaluations']['A'+str(waves)];report['A_gate']=dict(train=sum(last[s]['correct']for s in A),held=sum(last[s]['correct']for s in AH),full=all(last[s]['correct']for s in A+AH));save()
    if reference is not None:
     p=Path(reference);r=json.loads(p.read_bytes());require(r['status']=='complete'and r['seed']==seed and r['root_sha']==root and r['root_restored'],'complete identity reference')
     report['reference_sha']=hashlib.sha256(p.read_bytes()).hexdigest();report['reference_A_exact']=all(receipt_equal(report['A_evaluations'][k],r['A_evaluations'][k])for k in report['A_evaluations']);save()
     require(report['reference_A_exact'],'same-seed original A actual receipt mismatch')
    if report['A_gate']['train']+report['A_gate']['held']!=6:report.update(status='complete',qualification='NO_A_GATE');save();return
    cp=BridgeCheckpoint(core,bridge);report['fork_root']=dict(owner_sha=cp.owner,sidecar_sha=cp.side,bank_sha=cp.bank,trace_sha=cp.trace);save()
    for mode in MODES:
     start_receipt=cp.restore();require(start_receipt==report['fork_root'],'matched common A fork start');p=copy.deepcopy(policy);arm=dict(root=start_receipt,lessons=[],evaluations={});report['B_arms'][mode]=arm;map0=NativeIdentityMAP(core,bridge,'identity_context')
     with map0.scope():
      before=ex.evaluate(A+AH,features_for=A+AH);require(before=={s:last[s]for s in A+AH},'identity factor altered anchored existing A before B');arm['A_pre_exact']=True;arm['B_zero']=ex.evaluate(B+BH,features_for=B+BH);save()
      for wave in range(1,b_waves+1):
       for sid in B:
        before_owner=pin(core);before_side=side_digest(bridge);old=ex.evaluate(A,features_for=A,max_tokens=4)
        require(ex.last_eval_verified and ex.last_eval_owner==before_owner and pin(core)==before_owner and side_digest(bridge)==before_side,'actual current A witness read changed owner')
        witness=[];receipt=[]
        for old_sid,row in old.items():
         if row['correct'] and last[old_sid]['correct'] and row['preparation'][0]['bound']:
          for ev in row['rows']:
           require(ev['eventful']and ev.get('target')==ev['winner']and 'feature'in ev,'actual acquired old source event')
           feature=torch.tensor(ev['feature'],dtype=loop.w_projector.dtype);require(t_sha(feature)==ev['feature_sha'],'actual source witness SHA');identity=panel[old_sid].cue.literal
           anchor=last[old_sid]['rows'][ev['position']];require(last[old_sid]['correct'] and anchor.get('target')==ev['target'] and anchor.get('target_margin',0)>0,'same actual A6 positive source-position anchor');witness.append(dict(source=old_sid,context=identity,feature_sha=ev['feature_sha'],feature=feature,score_sha=ev['scores_sha'],target_col=loop.token_to_col[ev['target']],anchor_margin=float(anchor['target_margin'])));receipt.append(dict(source=old_sid,identity=identity,feature_sha=ev['feature_sha'],feature=ev['feature'],score_sha=ev['scores_sha'],position=ev['position'],frame_ticks=ev['frame_ticks'],owner=before_owner,anchor_margin=float(anchor['target_margin'])))
        credit=PhaseSlabCredit(mode,bridge,witness);require(all(w['context']!=panel[sid].cue.literal for w in witness),'different old/new observed source identity')
        l=ex.teach(sid,len(report['A_lessons'])+len(arm['lessons'])+1,credit);l.update(phase='B',wave=wave,current_old_witnesses=receipt,old_known_correct={s:v['correct']for s,v in old.items()},witness_ticks=sum(v['ticks']for v in old.values()),before_owner=before_owner,before_sidecar=before_side);arm['lessons'].append(l);save()
       if wave==1 or wave==b_waves:
        z=ex.evaluate(A+AH+B+BH,features_for=A+AH+B+BH);arm['evaluations']['B'+str(wave)]=z;save();print(seed,mode,'B',wave,strict(z),flush=True)
     arm['map_receipts']=map0.summary;arm['applied_dose']=sum(float(c.get('local',{}).get('certificate',{}).get('actual_norm',0.))for l in arm['lessons']for c in l['credit']if c.get('local')is not None);arm['phase_dose']={role:sum(float(c.get('local',{}).get('certificate',{}).get('actual_norm',0.))for l in arm['lessons']for c in l['credit']if c.get('local')is not None and c['role']==role)for role in ('ONSET','STOP','CONTINUE')};arm['wave_dose']={str(wave):sum(float(c.get('local',{}).get('certificate',{}).get('actual_norm',0.))for l in arm['lessons']if l['wave']==wave for c in l['credit']if c.get('local')is not None)for wave in range(1,b_waves+1)};arm['actual_ticks']=sum(l['ticks']for l in arm['lessons']);final=arm['evaluations']['B'+str(b_waves)];old=[s for s in A+AH if last[s]['correct']];arm['outcome']=dict(A_previous=len(old),A_retained=sum(final[s]['correct']for s in old),A_all=sum(final[s]['correct']for s in A+AH),B_all=sum(final[s]['correct']for s in B+BH));save()
     if mode=='phase_slab':
      swapped=NativeIdentityMAP(core,bridge,'identity_context',{ANCHOR:other,other:ANCHOR})
      with swapped.scope():arm['swapped']=ex.evaluate(A+AH+B+BH,features_for=A+AH+B+BH)
      repeat=NativeIdentityMAP(core,bridge,'identity_context')
      with repeat.scope():arm['repeat']=ex.evaluate(A+AH+B+BH,features_for=A+AH+B+BH)
      require(arm['repeat']==final,'actual identity swap original repeat mismatch');arm['repeat_exact']=True;arm['swap_receipts']=swapped.summary;save()
     neg=tuple(q.source_id for q in panel.values()if q.split=='negative'and q.operation=='partner');old_truth=ex.teacher;ex.teacher={**truth,**{sid:{'response':'unknown'}for sid in neg}}
     try:
      ns=NativeIdentityMAP(core,bridge,'identity_context')
      with ns.scope():arm['negative']=ex.evaluate(neg,max_tokens=3)
      arm['negative_map_receipts']=ns.summary
     finally:ex.teacher=old_truth
     arm['fork_restored']=cp.restore();require(arm['fork_restored']==report['fork_root'],'exact common A restored after B');save()
    p=[report['B_arms'][k]for k in ('phase_slab','sham_slab')];ds=[x['applied_dose']for x in p];ticks=[x['actual_ticks']for x in report['B_arms'].values()];report['dose_matched']=len(set(ticks))==1 and max(ds)>0 and abs(ds[0]-ds[1])/max(ds)<=.05;report.update(status='complete',qualification='OBSERVED_FORK')
   except BaseException as e:report['failure']=dict(kind=type(e).__name__,reason=str(e),traceback=traceback.format_exc());save();raise
   finally:bridge.close();ex.restore(initial,root);report['root_restored']=True;report['seconds']=time.monotonic()-start;save()
  finally:core.close()
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--seed',type=int,choices=(8921,9081),required=True);p.add_argument('--waves',type=int,default=6);p.add_argument('--b-waves',type=int,default=3);p.add_argument('--shape',type=int,nargs=2,default=(4,256));p.add_argument('--reference',type=Path);a=p.parse_args();torch.set_num_threads(1);run(a.seed,a.assets,a.out,a.waves,a.b_waves,tuple(a.shape),a.reference)
