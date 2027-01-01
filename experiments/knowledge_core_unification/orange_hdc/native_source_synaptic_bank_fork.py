"""Actual common A source-conditioned sparse native synaptic bank fork."""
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

MODES=('source_synaptic_bank',)
def run(seed,assets,out,waves,b_waves,shape,reference=None,cold_archive=None,cold_archive_sha=None,packed_probe=False,preassembled_probe=False,strict_dependencies=False):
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
    require(reference is not None and type(cold_archive_sha)is str and len(cold_archive_sha)==64,'explicit externally pinned archive and original native reference')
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
    p0=Path(reference);r=json.loads(p0.read_bytes());require(r['status']=='complete'and r['seed']==seed and r['root_sha']==root and r['root_restored']and r['source_pins']==pins,'exact completed original common-A reference')
    report['reference_sha']=hashlib.sha256(p0.read_bytes()).hexdigest();report['reference_A_exact']=all(receipt_equal(report['A_evaluations'][k],r['A_evaluations'][k])for k in report['A_evaluations']);save()
    require(report['reference_A_exact'],'same-source original common A exact receipts')
    if not report['A_gate']['full']:
     report.update(status='complete',qualification='NO_A_GATE');save();return
    cp=BridgeCheckpoint(core,bridge);report['fork_root']=dict(owner_sha=cp.owner,sidecar_sha=cp.side,bank_sha=cp.bank,trace_sha=cp.trace);save()
    require(report['fork_root']==r['fork_root'],'exact original common A fork root')
    a0=cp.restore();require(a0==report['fork_root'],'matched common A fork start')
    from native_source_synaptic_bank import NativeSourceSynapticBank,digest
    from native_flat_scope import t_sha
    from native_synaptic_bank import owner_guard_fields
    report['source_bank_owner_guard']=owner_guard_fields(core.spiking_language_loop);save()
    bank=NativeSourceSynapticBank(core,bridge,other,strict_dependencies=strict_dependencies);p=copy.deepcopy(policy);arm=dict(root=a0,lessons=[],evaluations={});report['B_arms']['source_synaptic_bank']=arm
    base_W=t_sha(loop.w_projector);arm['base_W']=base_W
    map0=NativeIdentityMAP(core,bridge,'identity_context')
    from actual_score_crossover import capture,crossover
    first_score=None
    try:
     with map0.scope(),bank.scope():
      before=ex.evaluate(A+AH,features_for=A+AH);require(receipt_equal(before,{s:last[s]for s in A+AH})and t_sha(loop.w_projector)==base_W,'source bank old anchor A exact');arm['A_pre_exact']=True
      arm['B_zero']=ex.evaluate(B+BH,features_for=B+BH);require(receipt_equal(arm['B_zero'],r['B_arms']['identity_context']['B_zero']),'empty bank exact original B zero');save()
      for wave in range(1,b_waves+1):
       for sid in B:
        l=ex.teach(sid,len(report['A_lessons'])+len(arm['lessons'])+1,p);l.update(phase='B',wave=wave,bank_state=digest(bank.bank),bank_write=bank.bank.receipts[-1],base_W=t_sha(loop.w_projector))
        require(l['base_W']==base_W,'source bank native base W exactly unchanged')
        arm['lessons'].append(l);save()
       if wave==1 or wave==b_waves:
        bd=digest(bank.bank);q=ex.evaluate(A+AH+B+BH,features_for=A+AH+B+BH);require(bd==digest(bank.bank)and t_sha(loop.w_projector)==base_W,'readonly native bank exact state')
        arm['evaluations']['B'+str(wave)]=q;save();print(seed,'source_synaptic_bank',wave,strict(q),flush=True)
        weights={'old':loop.w_projector,'new':bank.bank._restore(other)}
        score_capture=capture(core,bridge,q,weights)
        from actual_packed_bank_shadow import audit as packed_shadow_audit
        try:
         arm.setdefault('actual_packed_score_shadow',{})['B'+str(wave)]=packed_shadow_audit(score_capture,bank.bank,other)
        except (ValueError,RuntimeError,TypeError,KeyError,AttributeError) as e:
         arm.setdefault('actual_packed_score_shadow',{})['B'+str(wave)]=dict(status='refused_or_failed',reason=str(e),no_runtime_return=True)
        if wave==1:first_score=score_capture
        elif first_score is not None:
         arm['observed_score_crossover']=crossover(first_score,score_capture,private_ablation=True);first_score=None
        save();del weights,score_capture
      arm['map_receipts']=map0.summary
      final=arm['evaluations']['B'+str(b_waves)];old=[s for s in A+AH if last[s]['correct']]
      arm['outcome']=dict(A_previous=len(old),A_retained=sum(final[s]['correct']for s in old),A_all=sum(final[s]['correct']for s in A+AH),B_all=sum(final[s]['correct']for s in B+BH))
      ref=r['B_arms']['identity_context'];arm['reference_outcome']=ref['outcome'];arm['reference_ticks']=[l['ticks']for l in ref['lessons']];arm['ticks_matched']=arm['reference_ticks']==[l['ticks']for l in arm['lessons']]
      arm['final_bank']=dict(digest=digest(bank.bank),payload_bytes=sum(cols.numel()*cols.element_size()+w.numel()*w.element_size()for cols,w,pin0 in bank.bank.banks.values()),commits=bank.bank.commits);save()
     # Fixed actual owner+base; only route is toggled, no label/score injection.
     bd=digest(bank.bank);native_owner=pin(core)
     off=NativeIdentityMAP(core,bridge,'identity_context')
     with off.scope():arm['bank_disabled']=ex.evaluate(A+AH+B+BH,features_for=A+AH+B+BH)
     require(pin(core)==native_owner and digest(bank.bank)==bd,'actual bank ablation did not change owner')
     on=NativeIdentityMAP(core,bridge,'identity_context')
     with on.scope(),bank.scope():arm['bank_reenabled']=ex.evaluate(A+AH+B+BH,features_for=A+AH+B+BH)
     require(receipt_equal(arm['bank_reenabled'],final)and digest(bank.bank)==bd,'exact actual bank route repeat');arm['repeat_exact']=True;save()
     if packed_probe:
      before=len(bank.packed_trace);bank.packed_reads=True
      try:
       packed_map=NativeIdentityMAP(core,bridge,'identity_context')
       with packed_map.scope(),bank.scope():arm['packed_native_read']=ex.evaluate(A+AH+B+BH,features_for=A+AH+B+BH)
       arm['packed_native_trace']=bank.packed_trace[before:]
       require(receipt_equal(arm['packed_native_read'],final)and pin(core)==native_owner and digest(bank.bank)==bd,'exact actual packed read same-owner whole behavior')
       arm['packed_native_read_exact']=True;save()
      finally:bank.packed_reads=False
     if preassembled_probe:
      from guarded_preassembled_native_read import prepare as prepare_tiles
      t=time.perf_counter();bank.native_tiles=prepare_tiles(bank.bank,other);tile_prepare_s=time.perf_counter()-t
      # Real same-owner timed strict repeat, then actual preassembled path; no teacher changes.
      t=time.perf_counter();strict_map=NativeIdentityMAP(core,bridge,'identity_context')
      with strict_map.scope(),bank.scope():strict_repeat=ex.evaluate(A+AH+B+BH,features_for=A+AH+B+BH)
      strict_s=time.perf_counter()-t
      require(receipt_equal(strict_repeat,final)and pin(core)==native_owner and digest(bank.bank)==bd,'exact actual strict timing repeat')
      before=len(bank.packed_trace);bank.packed_reads=True
      try:
       t=time.perf_counter();tile_map=NativeIdentityMAP(core,bridge,'identity_context')
       with tile_map.scope(),bank.scope():tile_repeat=ex.evaluate(A+AH+B+BH,features_for=A+AH+B+BH)
       tiled_s=time.perf_counter()-t;trace=bank.packed_trace[before:]
       require(receipt_equal(tile_repeat,final)and pin(core)==native_owner and digest(bank.bank)==bd and trace and all(z['preassembled_dense_call_eliminated']for z in trace),'exact actual native tiled no-credit full behavior')
       arm['preassembled_native_read']=dict(status='complete',evaluations=tile_repeat,strict_repeat_exact=True,actual_repeat_exact=True,trace=trace,prepare_s=tile_prepare_s,strict_s=strict_s,tiled_s=tiled_s,logical_snapshot_bytes=bank.native_tiles.logical_bytes);save()
      finally:bank.packed_reads=False;bank.native_tiles=None
     neg=tuple(q.source_id for q in panel.values()if q.split=='negative'and q.operation=='partner');old_truth=ex.teacher;ex.teacher={**truth,**{sid:{'response':'unknown'}for sid in neg}}
     try:
      ns=NativeIdentityMAP(core,bridge,'identity_context')
      with ns.scope(),bank.scope():arm['negative']=ex.evaluate(neg,max_tokens=3)
      arm['negative_map_receipts']=ns.summary
     finally:ex.teacher=old_truth
     require(digest(bank.bank)==bd and t_sha(loop.w_projector)==base_W,'exact negative bank read')
     arm['source_bank_trace']=bank.trace
     if strict_dependencies:
      arm['strict_dependency_receipt']=dict(commits=bank.dependency_commits,source_dependencies=[dict(source=d.source,revision=d.revision,raw_sha=d.raw_sha,fact_digest=d.fact_digest)for d in sorted(bank.dependencies.values(),key=lambda d:d.source)],pin=bank.dependency_pin);require(bank.dependency_commits==bank.bank.commits,'exact actual historical source dependency generation')
    finally:bank.close()
    arm['fork_restored']=cp.restore();require(arm['fork_restored']==report['fork_root'],'exact common A restored after B');save()
    report.update(status='complete',qualification='OBSERVED_FORK')
   except BaseException as e:report['failure']=dict(kind=type(e).__name__,reason=str(e),traceback=traceback.format_exc());save();raise
   finally:bridge.close();ex.restore(initial,root);report['root_restored']=True;report['seconds']=time.monotonic()-start;save()
  finally:core.close()
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--seed',type=int,required=True);p.add_argument('--waves',type=int,default=6);p.add_argument('--b-waves',type=int,default=3);p.add_argument('--shape',type=int,nargs=2,default=(4,256));p.add_argument('--reference',type=Path);p.add_argument('--cold-archive',type=Path);p.add_argument('--cold-archive-sha');p.add_argument('--packed-probe',action='store_true');p.add_argument('--preassembled-probe',action='store_true');p.add_argument('--strict-dependencies',action='store_true');a=p.parse_args();torch.set_num_threads(1);run(a.seed,a.assets,a.out,a.waves,a.b_waves,tuple(a.shape),a.reference,a.cold_archive,a.cold_archive_sha,a.packed_probe,a.preassembled_probe,a.strict_dependencies)
