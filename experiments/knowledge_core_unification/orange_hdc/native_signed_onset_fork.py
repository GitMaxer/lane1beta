"""Actual native signed onset training on fixed historical raw challenge owner."""
from pathlib import Path
import argparse,random,json,time,tempfile,shutil,hashlib,traceback,copy
import numpy as np
import torch
import panel as rp
from shared_pins import PINNED
from shared_stable_bridge import StableBridge
from native_flat_scope import require,pin,t_sha
from relation_acquisition import Experiment,A,AH,B,BH,strict
from bpe_input import BPECodec
from local_margin_credit import CreditPolicy
from native_identity_map import NativeIdentityMAP,ANCHOR
from native_onset_binding import SignedOnset
from bridge_checkpoint import BridgeCheckpoint
from receipt_serialization import equal
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14
from cold_projector_only import prepare,apply_core
def run(seed,assets,out,reference,archive,archive_sha):
 random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);start=time.monotonic();codec=BPECodec(assets)
 pins={p:hashlib.sha256((Path(rp.__file__).parent/p).read_bytes()).hexdigest()for p in PINNED};require(pins==PINNED,'shared source pins')
 raw=reference.read_bytes();ref=json.loads(raw);require(ref['status']=='complete'and ref['root_restored']and ref['seed']==seed and ref['source_pins']==pins and ref['waves']==6 and ref['b_waves']==3,'exact historical actual raw reference')
 panel={q.source_id:q for q in rp.source_panel()};truth=rp.teacher_inventory(rp.source_panel(),rp.observed_facts());shape=tuple(ref['shape']);other=ref['new_identity']
 report=dict(status='in_progress',seed=seed,shape=shape,source_pins=pins,A=A,AH=AH,B=B,BH=BH,waves=6,b_waves=3,reference_sha=hashlib.sha256(raw).hexdigest(),A_lessons=[],A_evaluations={},B_arms={})
 def save():
    p=out.with_suffix('.tmp');p.write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n');p.replace(out)
 save()
 with tempfile.TemporaryDirectory(prefix='orange-hdc205-')as tmp:
  d=Path(tmp);target=d/'data'/'gpt2';target.mkdir(parents=True)
  for n in ('vocab.json','merges.txt'):shutil.copyfile(assets/n,target/n)
  core=ZiwagoPureSynapticDialogueOrganismV14(root=d,workers=1,cpu_threads=1,seed=seed,cortical_shape=shape,speech_representation='coincidence',collect_telemetry=False)
  try:
   core.life.cfg.language_full_window=True;core.life.cfg.ticks_per_token=3;core.apical_feedback_enabled=True;core.use_ngrams=False;loop=core.spiking_language_loop;ids=tuple(sorted(core._id_to_token_raw));t=time.perf_counter();bundle,times=prepare(core.vsa_encoder,ids,archive,archive_sha)
   try:apply_core(core,bundle)
   finally:bundle.close()
   report['cold_boot']=dict(archive_sha=archive_sha,initialize_s=time.perf_counter()-t,stages=times,lazy_tdr_absent=not hasattr(core,'_tdr_index_cache'));require(len(loop.token_ids)==50257,'native full vocab');loop.representation_updates_enabled=False;loop.mesh_synapse_updates_enabled=False
   for sid in (*A,*AH,*B,*BH):
    q=panel[sid];ids0=core.encode_text(q.prompt);answer=truth[sid]['response'];t0=core.encode_text(answer);require(tuple(ids0)==codec.tokens(q.raw)[0]and len(t0)==1 and answer.encode()not in q.raw and t0[0]not in ids0,'actual source teacher absent from prompt')
   initial=core.export_runtime_state();root=data_sha256(initial);report['root_sha']=root;require(root==ref['root_sha'],'actual original native initial root parity');report['cold_boot']['exact_original_initial_root']=True
   bridge=StableBridge(core,'context');ex=Experiment(core,bridge,panel,truth,report,save);policy=CreditPolicy('waterfill',cap=256);m=NativeIdentityMAP(core,bridge,'context_only');signed=SignedOnset(loop);save()
   try:
    with signed.scope():
     with m.scope():
      report['A_evaluations']['0']=ex.evaluate(A+AH+B+BH,features_for=A+AH+B+BH);save()
      for wave in range(1,7):
       for sid in A:
        z=ex.teach(sid,len(report['A_lessons'])+1,policy);z.update(phase='A',wave=wave);report['A_lessons'].append(z);save()
       if wave%2==0:
        q=ex.evaluate(A+AH+B+BH,features_for=A+AH+B+BH);report['A_evaluations']['A'+str(wave)]=q;save();print(seed,'signed common A',wave,strict(q),flush=True)
     report['A_map_receipts']=m.summary;last=report['A_evaluations']['A6'];report['A_gate']=dict(train=sum(last[s]['correct']for s in A),held=sum(last[s]['correct']for s in AH),full=all(last[s]['correct']for s in A+AH));report['A_ticks_matched']=[l['ticks']for l in report['A_lessons']]==[l['ticks']for l in ref['A_lessons']];report['reference_A_gate']=ref['A_gate'];save()
     if not report['A_gate']['full']:
      report.update(status='complete',qualification='NO_A_GATE',onset_counts=signed.counts,onset_receipts=signed.rows);save();return
     cp=BridgeCheckpoint(core,bridge);report['fork_root']=dict(owner_sha=cp.owner,sidecar_sha=cp.side,bank_sha=cp.bank,trace_sha=cp.trace);p=copy.deepcopy(policy);arm=dict(root=cp.restore(),lessons=[],evaluations={});report['B_arms']['identity_context']=arm;map0=NativeIdentityMAP(core,bridge,'identity_context')
     with map0.scope():
      before=ex.evaluate(A+AH,features_for=A+AH);require(equal(before,{s:last[s]for s in A+AH}),'anchored A exact before B');arm['A_pre_exact']=True;arm['B_zero']=ex.evaluate(B+BH,features_for=B+BH);save()
      for wave in range(1,4):
       for sid in B:
        z=ex.teach(sid,len(report['A_lessons'])+len(arm['lessons'])+1,p);z.update(phase='B',wave=wave);arm['lessons'].append(z);save()
       if wave in (1,3):
        q=ex.evaluate(A+AH+B+BH,features_for=A+AH+B+BH);arm['evaluations']['B'+str(wave)]=q;save();print(seed,'signed B',wave,strict(q),flush=True)
     arm['map_receipts']=map0.summary;final=arm['evaluations']['B3'];rr=ref['B_arms']['identity_context'];arm['outcome']=dict(A_previous=6,A_retained=sum(final[s]['correct']for s in A+AH),A_all=sum(final[s]['correct']for s in A+AH),B_all=sum(final[s]['correct']for s in B+BH));arm['reference_outcome']=rr['outcome'];arm['ticks_matched']=[l['ticks']for l in arm['lessons']]==[l['ticks']for l in rr['lessons']];save()
     owner=pin(core);signed.enabled=False
     try:
      off=NativeIdentityMAP(core,bridge,'identity_context')
      with off.scope():arm['raw_code_off']=ex.evaluate(A+AH+B+BH,features_for=A+AH+B+BH)
      require(pin(core)==owner,'same owner raw-code ablation')
     finally:signed.enabled=True
     on=NativeIdentityMAP(core,bridge,'identity_context')
     with on.scope():arm['signed_code_on']=ex.evaluate(A+AH+B+BH,features_for=A+AH+B+BH)
     require(equal(arm['signed_code_on'],final)and pin(core)==owner,'exact same-owner signed code repeat');arm['repeat_exact']=True;save()
     neg=tuple(q.source_id for q in panel.values()if q.split=='negative'and q.operation=='partner');old_truth=ex.teacher;ex.teacher={**truth,**{sid:{'response':'unknown'}for sid in neg}}
     try:
      ns=NativeIdentityMAP(core,bridge,'identity_context')
      with ns.scope():arm['negative']=ex.evaluate(neg,max_tokens=3)
      arm['negative_map_receipts']=ns.summary
     finally:ex.teacher=old_truth
     arm['fork_restored']=cp.restore();require(arm['fork_restored']==report['fork_root'],'exact common A source/physical fork restored')
     report.update(status='complete',qualification='OBSERVED_FORK',onset_counts=signed.counts,onset_receipts=signed.rows)
   except BaseException as e:report['failure']=dict(kind=type(e).__name__,reason=str(e),traceback=traceback.format_exc());save();raise
   finally:bridge.close();ex.restore(initial,root);report['root_restored']=True;report['seconds']=time.monotonic()-start;save()
  finally:core.close()
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--seed',type=int,required=True);p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--reference',type=Path,required=True);p.add_argument('--cold-archive',type=Path,required=True);p.add_argument('--cold-archive-sha',required=True);a=p.parse_args();torch.set_num_threads(1);run(a.seed,a.assets,a.out,a.reference,a.cold_archive,a.cold_archive_sha)
