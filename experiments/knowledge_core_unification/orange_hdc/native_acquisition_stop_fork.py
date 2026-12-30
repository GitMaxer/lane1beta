"""Exact common A train-only acquisition gate, full native same-exposure diagnostic zero-credit fork."""
from pathlib import Path
from receipt_serialization import equal as receipt_equal
import argparse,random,json,time,tempfile,shutil,hashlib,traceback,copy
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
from bridge_checkpoint import BridgeCheckpoint
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14

MODES=('train_gate_zero',)
def run(seed,assets,out,waves,b_waves,shape,reference=None,cold_archive=None,cold_archive_sha=None,alignment_probe=False,alignment_score_probe=False):
 random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);start=time.monotonic();codec=BPECodec(assets)
 pins={p:hashlib.sha256((Path(rp.__file__).parent/p).read_bytes()).hexdigest()for p in PINNED};require(pins==PINNED,'shared source pins')
 panel={q.source_id:q for q in rp.source_panel()};truth=rp.teacher_inventory(rp.source_panel(),rp.observed_facts());require(all(panel[s].cue.literal==ANCHOR for s in A+AH),'exact common A literal anchor');other={panel[s].cue.literal for s in B+BH};require(len(other)==1 and ANCHOR not in other,'new observed B source identity');other=next(iter(other))
 report=dict(status='in_progress',seed=seed,shape=shape,source_pins=pins,A=A,AH=AH,B=B,BH=BH,waves=waves,b_waves=b_waves,anchor=ANCHOR,new_identity=other,A_lessons=[],A_evaluations={},B_arms={})
 def save():p=out.with_suffix('.tmp');p.write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n');p.replace(out)
 save()
 with tempfile.TemporaryDirectory(prefix='orange-hdc-identity-fork-')as tmp:
  d=Path(tmp);target=d/'data'/'gpt2';target.mkdir(parents=True)
  for n in ('vocab.json','merges.txt'):shutil.copyfile(assets/n,target/n)
  core=ZiwagoPureSynapticDialogueOrganismV14(root=d,workers=1,cpu_threads=1,seed=seed,cortical_shape=tuple(shape),speech_representation='coincidence',collect_telemetry=False)
  try:
   core.life.cfg.language_full_window=True;core.life.cfg.ticks_per_token=3;core.apical_feedback_enabled=True;core.use_ngrams=False;loop=core.spiking_language_loop;ids=tuple(sorted(core._id_to_token_raw))
   if cold_archive is not None:
    require(reference is not None and type(cold_archive_sha)is str and len(cold_archive_sha)==64,'explicit pinned source archive and original native reference')
    from cold_projector_only import prepare,apply_core
    t=time.perf_counter();bundle,times=prepare(core.vsa_encoder,ids,cold_archive,cold_archive_sha)
    try:apply_core(core,bundle)
    finally:bundle.close()
    report['cold_projector_boot']=dict(archive_sha=cold_archive_sha,stages=times,initialize_s=time.perf_counter()-t,lazy_tdr_absent=not hasattr(core,'_tdr_index_cache'));save()
   else:
    require(cold_archive_sha is None,'archive digest without explicit source');loop.ensure_tokens(ids)
   require(len(loop.token_ids)==50257,'full vocab');loop.representation_updates_enabled=False;loop.mesh_synapse_updates_enabled=False
   for sid in (*A,*AH,*B,*BH):
    q=panel[sid];ids=core.encode_text(q.prompt);answer=truth[sid]['response'];t=core.encode_text(answer);require(tuple(ids)==codec.tokens(q.raw)[0]and len(t)==1 and answer.encode()not in q.raw and t[0]not in ids,'teacher absent from actual observed source')
   initial=core.export_runtime_state();root=data_sha256(initial);report['root_sha']=root
   if cold_archive is not None:
    stock=json.loads(Path(reference).read_bytes());exact=(stock['status']=='complete' and stock['seed']==seed and stock['root_sha']==root and stock['source_pins']==pins and stock['root_restored'])
    report['cold_projector_boot']['exact_original_initial_root']=exact;save()
    if not exact:
     report.update(status='refused_cold_root',qualification='NO_INITIAL_ROOT_PARITY');save();return
   bridge=StableBridge(core,'context');ex=Experiment(core,bridge,panel,truth,report,save);policy=CreditPolicy('waterfill',cap=256);m=NativeIdentityMAP(core,bridge,'context_only');save()
   try:
    with m.scope():
     report['A_evaluations']['0']=ex.evaluate(A+AH+B+BH,features_for=A+AH+B+BH);save()
     for wave in range(1,waves+1):
      for sid in A:
       row=ex.teach(sid,len(report['A_lessons'])+1,policy);row.update(phase='A',wave=wave);report['A_lessons'].append(row);save()
      if wave==waves or wave%2==0:
       result=ex.evaluate(A+AH+B+BH,features_for=A+AH+B+BH);report['A_evaluations']['A'+str(wave)]=result;save();print(seed,'common A',wave,strict(result),flush=True)
    report['A_map_receipts']=m.summary;last=report['A_evaluations']['A'+str(waves)];report['A_gate']=dict(train=sum(last[s]['correct']for s in A),held=sum(last[s]['correct']for s in AH),full=all(last[s]['correct']for s in A+AH));save()
    require(reference is not None,'terminal exact HDC22 reference required')
    p=Path(reference);r=json.loads(p.read_bytes());require(r['status']=='complete'and r['seed']==seed and r['root_sha']==root and r['root_restored']and r['source_pins']==pins,'exact completed original common-A reference')
    report['reference_sha']=hashlib.sha256(p.read_bytes()).hexdigest();report['reference_A_exact']=all(receipt_equal(report['A_evaluations'][k],r['A_evaluations'][k])for k in report['A_evaluations']);save()
    require(report['reference_A_exact'],'same-source original common A exact receipts')
    if not report['A_gate']['full']:
     report.update(status='complete',qualification='NO_A_GATE');save();return
    cp=BridgeCheckpoint(core,bridge);report['fork_root']=dict(owner_sha=cp.owner,sidecar_sha=cp.side,bank_sha=cp.bank,trace_sha=cp.trace);save()
    require(report['fork_root']==r['fork_root'],'exact original common A fork root')
    reference_arm=r['B_arms']['identity_context'];start_receipt=cp.restore();require(start_receipt==report['fork_root'],'matched common A fork start')
    pol=copy.deepcopy(policy);arm=dict(root=start_receipt,lessons=[],evaluations={},gate_receipts=[]);report['B_arms']['train_gate_zero']=arm
    map0=NativeIdentityMAP(core,bridge,'identity_context');gated=False
    from actual_score_crossover import capture,crossover
    first_score=None
    from native_flat_scope import t_sha
    from acquisition_stop_gate import train_gate,current_facts
    with map0.scope():
     before=ex.evaluate(A+AH,features_for=A+AH);require(receipt_equal(before,{s:last[s]for s in A+AH}),'anchored A exact before B');arm['A_pre_exact']=True
     arm['B_zero']=ex.evaluate(B+BH,features_for=B+BH);require(receipt_equal(arm['B_zero'],reference_arm['B_zero']),'exact reference B zero');save()
     for wave in range(1,b_waves+1):
      for sid in B:
       before_W=t_sha(loop.w_projector)if gated else None
       l=ex.teach(sid,len(report['A_lessons'])+len(arm['lessons'])+1,pol);l.update(phase='B',wave=wave,gated_before=gated)
       if gated:
        l['before_W']=before_W;l['after_W']=t_sha(loop.w_projector)
        require(l['before_W']==l['after_W']and all(c['local']is None or c['local']['applied_norm']==0 for c in l['credit']),'actual zero projector dose and exact W')
       elif wave==1:
        old=reference_arm['lessons'][len(arm['lessons'])];require(receipt_equal({k:v for k,v in l.items()if k!='gated_before'},old),'actual first B teacher prefix exact')
       arm['lessons'].append(l);save()
      # Only current TRAIN free reads compose the admission predicate.
      root0=pin(core);z=ex.evaluate(A+B,features_for=A+B)
      require(ex.last_eval_verified and ex.last_eval_owner==root0 and pin(core)==root0,'actual train gate read restored')
      if wave==1:require(receipt_equal(z,{s:reference_arm['evaluations']['B1'][s]for s in A+B}),'actual reference first B train gate receipt')
      facts=current_facts(core,bridge,A+B);passed=train_gate(z,A+B,facts);require(pin(core)==root0,"current fact check did not change owner")
      if passed and not gated:
       gated=True;arm['gate_wave']=wave
       pol.mode='diagnostic_zero';pol.dose=0.
      arm['gate_receipts'].append(dict(wave=wave,train_scope=list(A+B),owner=root0,passed=passed,active_next=gated,train=z,current_facts=facts));save()
      if wave in (1,b_waves):
       # Held results occur only after gate decision was saved.
       full=ex.evaluate(A+AH+B+BH,features_for=A+AH+B+BH);arm['evaluations']['B'+str(wave)]=full;save()
       if wave==1:
        require(receipt_equal(full,reference_arm['evaluations']['B1']),'actual original B1 full receipt after fixed decision')
        first_score=capture(core,bridge,full,{'all':loop.w_projector})
       elif wave==b_waves and first_score is not None:
        arm['observed_score_crossover']=crossover(first_score,capture(core,bridge,full,{'all':loop.w_projector}));first_score=None;save()
       print(seed,'train_gate_zero',wave,strict(full),'gate',arm.get('gate_wave'),flush=True)
     arm['map_receipts']=map0.summary
     final=arm['evaluations']['B'+str(b_waves)];old=[s for s in A+AH if last[s]['correct']]
     arm['outcome']=dict(A_previous=len(old),A_retained=sum(final[s]['correct']for s in old),A_all=sum(final[s]['correct']for s in A+AH),B_all=sum(final[s]['correct']for s in B+BH))
     arm['reference_outcome']=reference_arm['outcome'];arm['reference_actual_ticks']=[l['ticks']for l in reference_arm['lessons']];arm['actual_ticks']=[l['ticks']for l in arm['lessons']];arm['ticks_matched']=arm['actual_ticks']==arm['reference_actual_ticks'];save()
    neg=tuple(q.source_id for q in panel.values()if q.split=='negative'and q.operation=='partner');old_truth=ex.teacher;ex.teacher={**truth,**{sid:{'response':'unknown'}for sid in neg}}
    try:
     ns=NativeIdentityMAP(core,bridge,'identity_context')
     with ns.scope():arm['negative']=ex.evaluate(neg,max_tokens=3)
     arm['negative_map_receipts']=ns.summary
    finally:ex.teacher=old_truth
    if alignment_probe:
     if arm.get('gate_wave')==1 and b_waves==3 and arm.get('observed_score_crossover',{}).get('B1_W_pins')==arm.get('observed_score_crossover',{}).get('B3_W_pins'):
      from source_alignment_fork import run as alignment
      alignment(core,bridge,ex,arm,save,alignment_score_probe)
     else:arm['alignment_probe']=dict(status='not_admitted',reason='no exact frozen-W B1 to B3 source history')
    arm['fork_restored']=cp.restore();require(arm['fork_restored']==report['fork_root'],'exact common A restored after B');save()
    report.update(status='complete',qualification='OBSERVED_FORK',gate_before_held=True)
   except BaseException as e:report['failure']=dict(kind=type(e).__name__,reason=str(e),traceback=traceback.format_exc());save();raise
   finally:bridge.close();ex.restore(initial,root);report['root_restored']=True;report['seconds']=time.monotonic()-start;save()
  finally:core.close()
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--seed',type=int,required=True);p.add_argument('--waves',type=int,default=6);p.add_argument('--b-waves',type=int,default=3);p.add_argument('--shape',type=int,nargs=2,default=(4,256));p.add_argument('--reference',type=Path);p.add_argument('--cold-archive',type=Path);p.add_argument('--cold-archive-sha');p.add_argument('--alignment-probe',action='store_true');p.add_argument('--alignment-score-probe',action='store_true');a=p.parse_args();torch.set_num_threads(1);run(a.seed,a.assets,a.out,a.waves,a.b_waves,tuple(a.shape),a.reference,a.cold_archive,a.cold_archive_sha,a.alignment_probe or a.alignment_score_probe,a.alignment_score_probe)
