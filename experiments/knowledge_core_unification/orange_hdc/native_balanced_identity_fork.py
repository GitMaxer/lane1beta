"""Actual common A frozen train-only discrepancy-balanced identity fork."""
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

MODES=('balanced_identity',)
def run(seed,assets,out,waves,b_waves,shape,reference=None):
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
   core.life.cfg.language_full_window=True;core.life.cfg.ticks_per_token=3;core.apical_feedback_enabled=True;core.use_ngrams=False;loop=core.spiking_language_loop;loop.ensure_tokens(tuple(sorted(core._id_to_token_raw)));require(len(loop.token_ids)==50257,'full vocab');loop.representation_updates_enabled=False;loop.mesh_synapse_updates_enabled=False
   for sid in (*A,*AH,*B,*BH):
    q=panel[sid];ids=core.encode_text(q.prompt);answer=truth[sid]['response'];t=core.encode_text(answer);require(tuple(ids)==codec.tokens(q.raw)[0]and len(t)==1 and answer.encode()not in q.raw and t[0]not in ids,'teacher absent from actual observed source')
   initial=core.export_runtime_state();root=data_sha256(initial);report['root_sha']=root;bridge=StableBridge(core,'context');ex=Experiment(core,bridge,panel,truth,report,save);policy=CreditPolicy('waterfill',cap=256);m=NativeIdentityMAP(core,bridge,'context_only');save()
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
    from balanced_identity_mask import design
    from native_balanced_identity_map import NativeBalancedIdentityMAP
    from native_identity_map import identity_mask
    from native_flat_scope import t_sha
    # Current actual TRAIN inputs only, under stock context map. All read-only.
    fitmap=NativeIdentityMAP(core,bridge,'context_only')
    with fitmap.scope():fit=ex.evaluate(A+B,features_for=A+B)
    require(ex.last_eval_verified and pin(core)==cp.owner and receipt_equal(fit,{s:last[s]for s in A+B}),'exact current A6 training-only fit receipts')
    aa=[];bb=[];fit_rows=[]
    def frow(sid,rr):
     x=torch.tensor(rr['feature'],dtype=torch.float32)
     require(t_sha(x)==rr['feature_sha']and rr['eventful']and fit[sid]['preparation'][0]['bound'],'actual current observed source train geometry')
     fit_rows.append(dict(source=sid,position=rr['position'],feature_sha=rr['feature_sha'],frame_ticks=rr['frame_ticks']))
     return x.numpy().astype(np.float64)
    for sid in A:
     require(fit[sid]['correct'] and all(rr.get('target')==rr['winner'] for rr in fit[sid]['rows']),'actual existing correct train witness')
     for rr in fit[sid]['rows']:aa.append(frow(sid,rr))
    for sid in B:
     rr=fit[sid]['rows'][0]
     if not rr['eventful']or 'feature'not in rr:
      report.update(status='complete',qualification='NO_B_FIT',fit_scope=list(A+B),fit_rows=fit_rows);save();return
     bb.append(frow(sid,rr))
    q=panel[B[0]];fixed=(identity_mask(516,q.cue.role,q.context.literal,q.operation,q.cue.literal,'identity_context')*identity_mask(516,q.cue.role,q.context.literal,q.operation,q.cue.literal,'context_only')).numpy().astype(np.float64)
    t0=time.monotonic();_,sign,stats=design(np.stack(aa),np.stack(bb),fixed,seed+10200);sign=torch.tensor(sign,dtype=torch.float32)
    report['frozen_fit']=dict(scope=list(A+B),rows=fit_rows,objective=stats,sign_sha=t_sha(sign),sign=sign.tolist(),seconds=time.monotonic()-t0,owner=cp.owner,no_held_fit=True);save()
    a0=cp.restore();require(a0==report['fork_root'],'matched common A fork start')
    p=copy.deepcopy(policy);arm=dict(root=a0,lessons=[],evaluations={});report['B_arms']['balanced_identity']=arm
    map0=NativeBalancedIdentityMAP(core,bridge,other,sign)
    from actual_score_crossover import capture,crossover
    first_score=None
    with map0.scope():
     before=ex.evaluate(A+AH,features_for=A+AH);require(receipt_equal(before,{s:last[s]for s in A+AH}),'optimized new identity changed A geometry');arm['A_pre_exact']=True
     arm['B_zero']=ex.evaluate(B+BH,features_for=B+BH);save()
     for wave in range(1,b_waves+1):
      for sid in B:
       l=ex.teach(sid,len(report['A_lessons'])+len(arm['lessons'])+1,p);l.update(phase='B',wave=wave);arm['lessons'].append(l);save()
      if wave==1 or wave==b_waves:
       q=ex.evaluate(A+AH+B+BH,features_for=A+AH+B+BH);arm['evaluations']['B'+str(wave)]=q;save();print(seed,'balanced_identity',wave,strict(q),flush=True)
       if wave==1:first_score=capture(core,bridge,q,{'all':loop.w_projector})
       elif first_score is not None:
        arm['observed_score_crossover']=crossover(first_score,capture(core,bridge,q,{'all':loop.w_projector}));first_score=None;save()
     arm['map_receipts']=map0.summary;arm['same_hop_stamps']=map0.hops
     final=arm['evaluations']['B'+str(b_waves)];old=[s for s in A+AH if last[s]['correct']]
     arm['outcome']=dict(A_previous=len(old),A_retained=sum(final[s]['correct']for s in old),A_all=sum(final[s]['correct']for s in A+AH),B_all=sum(final[s]['correct']for s in B+BH))
     ref=r['B_arms']['identity_context'];arm['reference_outcome']=ref['outcome'];arm['reference_ticks']=[l['ticks']for l in ref['lessons']];arm['ticks_matched']=arm['reference_ticks']==[l['ticks']for l in arm['lessons']];save()
    swapped=NativeBalancedIdentityMAP(core,bridge,other,sign,{ANCHOR:other,other:ANCHOR})
    with swapped.scope():arm['swapped']=ex.evaluate(A+AH+B+BH,features_for=A+AH+B+BH)
    repeat=NativeBalancedIdentityMAP(core,bridge,other,sign)
    with repeat.scope():arm['repeat']=ex.evaluate(A+AH+B+BH,features_for=A+AH+B+BH)
    require(receipt_equal(arm['repeat'],final),'actual optimized identity swap repeat mismatch');arm['repeat_exact']=True;arm['swap_receipts']=swapped.summary;save()
    neg=tuple(q.source_id for q in panel.values()if q.split=='negative'and q.operation=='partner');old_truth=ex.teacher;ex.teacher={**truth,**{sid:{'response':'unknown'}for sid in neg}}
    try:
     ns=NativeBalancedIdentityMAP(core,bridge,other,sign)
     with ns.scope():arm['negative']=ex.evaluate(neg,max_tokens=3)
     arm['negative_map_receipts']=ns.summary
    finally:ex.teacher=old_truth
    arm['fork_restored']=cp.restore();require(arm['fork_restored']==report['fork_root'],'exact common A restored after B');save()
    report.update(status='complete',qualification='OBSERVED_FORK')
   except BaseException as e:report['failure']=dict(kind=type(e).__name__,reason=str(e),traceback=traceback.format_exc());save();raise
   finally:bridge.close();ex.restore(initial,root);report['root_restored']=True;report['seconds']=time.monotonic()-start;save()
  finally:core.close()
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--seed',type=int,required=True);p.add_argument('--waves',type=int,default=6);p.add_argument('--b-waves',type=int,default=3);p.add_argument('--shape',type=int,nargs=2,default=(4,256));p.add_argument('--reference',type=Path);a=p.parse_args();torch.set_num_threads(1);run(a.seed,a.assets,a.out,a.waves,a.b_waves,tuple(a.shape),a.reference)
