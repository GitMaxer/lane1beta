"""Prospective actual common-A Orange B Mesh simplex vs stock/common sham."""
from pathlib import Path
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
from native_simplex_mesh import NativeSimplexMesh,source_key,MODES
from bridge_checkpoint import BridgeCheckpoint
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14

def run(seed,assets,out,shape):
 random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);start=time.monotonic();codec=BPECodec(assets);pins={p:hashlib.sha256((Path(rp.__file__).parent/p).read_bytes()).hexdigest()for p in PINNED};require(pins==PINNED,'shared exact pins');panel={q.source_id:q for q in rp.source_panel()};truth=rp.teacher_inventory(rp.source_panel(),rp.observed_facts());keys=tuple(sorted({source_key(panel[s].cue.literal,panel[s].cue.role,panel[s].context.literal,panel[s].operation)for s in B+BH}));require(len(keys)==2 and all(panel[s].cue.literal==ANCHOR for s in A+AH)and all(panel[s].cue.literal!=ANCHOR for s in B+BH),'fixed observed source atlas');report=dict(status='in_progress',seed=seed,shape=shape,source_pins=pins,keys=keys,A=A,AH=AH,B=B,BH=BH,A_lessons=[],A_evaluations={},B_arms={})
 def save():p=out.with_suffix('.tmp');p.write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n');p.replace(out)
 def limit():require(time.monotonic()-start<3500 and resource.getrusage(resource.RUSAGE_SELF).ru_maxrss<=3500000,'bounded actual owner')
 save()
 with tempfile.TemporaryDirectory(prefix='orange-hdc-simplex-mesh-')as tmp:
  d=Path(tmp);target=d/'data'/'gpt2';target.mkdir(parents=True)
  for n in ('vocab.json','merges.txt'):shutil.copyfile(assets/n,target/n)
  core=ZiwagoPureSynapticDialogueOrganismV14(root=d,workers=1,cpu_threads=1,seed=seed,cortical_shape=tuple(shape),speech_representation='coincidence',collect_telemetry=False)
  try:
   core.life.cfg.language_full_window=True;core.life.cfg.ticks_per_token=3;core.apical_feedback_enabled=True;core.use_ngrams=False;loop=core.spiking_language_loop;loop.ensure_tokens(tuple(sorted(core._id_to_token_raw)));require(tuple(loop.token_ids)==tuple(range(50257)),'exact full vocab');loop.representation_updates_enabled=False;loop.mesh_synapse_updates_enabled=False
   for sid in A+AH+B+BH:
    q=panel[sid];ids=core.encode_text(q.prompt);answer=truth[sid]['response'];t=core.encode_text(answer);require(tuple(ids)==codec.tokens(q.raw)[0]and len(t)==1 and answer.encode()not in q.raw and t[0]not in ids,'teacher absent from actual observed source')
   initial=core.export_runtime_state();root=data_sha256(initial);report['root_sha']=root;bridge=StableBridge(core,'context');ex=Experiment(core,bridge,panel,truth,report,save);policy=CreditPolicy('waterfill',cap=256);m=NativeIdentityMAP(core,bridge,'identity_context');save()
   try:
    with m.scope():
     for wave in range(1,7):
      for sid in A:
       limit();row=ex.teach(sid,len(report['A_lessons'])+1,policy);row.update(phase='A',wave=wave);report['A_lessons'].append(row);save()
      if wave in(2,4,6):report['A_evaluations']['A'+str(wave)]=ex.evaluate(A+AH,features_for=A);save()
    a6=report['A_evaluations']['A6'];report['A_gate']=sum(a6[s]['correct']for s in A+AH);save()
    if report['A_gate']!=6:report.update(status='complete',qualification='NO_A_GATE');save();return
    cp=BridgeCheckpoint(core,bridge);report['fork_root']=dict(owner_sha=cp.owner,sidecar_sha=cp.side,bank_sha=cp.bank,trace_sha=cp.trace)
    for mode in MODES:
     limit();require(cp.restore()==report['fork_root'],'exact common A fork');p=copy.deepcopy(policy);m=NativeIdentityMAP(core,bridge,'identity_context');simplex=NativeSimplexMesh(core,bridge,mode,seed,keys);arm=dict(lessons=[],evaluations={});report['B_arms'][mode]=arm
     with m.scope(),simplex.scope():
      before=ex.evaluate(A+AH,features_for=A);require(before==a6,'anchored A pre-rehearsal exact');arm['A_pre_exact']=True;arm['B_zero']=ex.evaluate(B+BH,features_for=B);save()
      for wave in range(1,4):
       for sid in B:
        limit();l=ex.teach(sid,len(report['A_lessons'])+len(arm['lessons'])+1,p);l.update(phase='B',wave=wave);arm['lessons'].append(l);save()
       if wave in(1,3):arm['evaluations']['B'+str(wave)]=ex.evaluate(A+AH+B+BH,features_for=A+B);save()
      neg=tuple(q.source_id for q in panel.values()if q.split=='negative'and q.operation=='partner');old=ex.teacher;ex.teacher={**truth,**{sid:{'response':'unknown'}for sid in neg}}
      try:arm['negative']=ex.evaluate(neg,max_tokens=3)
      finally:ex.teacher=old
     arm['transport_receipts']=simplex.receipts;require(all(r['raw_sha']==r['delivered_sha']or r['stock_sha']==r['delivered_sha'] for r in simplex.receipts if r['reason']=='anchored_A_exact'),'anchored A exact transport');z=arm['evaluations']['B3'];arm['outcome']=dict(A=sum(z[s]['correct']for s in A+AH),B=sum(z[s]['correct']for s in B+BH),ticks=sum(l['ticks']for l in arm['lessons']),actual_norm=sum(float(c['local']['applied_norm'])for l in arm['lessons']for c in l['credit']if c.get('local')is not None),transport_count=sum(r['reason']=='transported'for r in simplex.receipts));arm['fork_restored']=cp.restore();require(arm['fork_restored']==report['fork_root'],'exact common A restored');save();print(seed,mode,arm['outcome'],flush=True)
    n=[report['B_arms'][m]['outcome']['actual_norm']for m in ('simplex','common')];ticks=[a['outcome']['ticks']for a in report['B_arms'].values()];report['dose_matched']=len(set(ticks))==1 and max(n)>0 and abs(n[0]-n[1])/max(n)<=.05;report.update(status='complete',qualification='OBSERVED_FORK');save()
   except BaseException as e:report['failure']=dict(kind=type(e).__name__,reason=str(e),traceback=traceback.format_exc());save();raise
   finally:bridge.close();ex.restore(initial,root);report['root_restored']=True;report['seconds']=time.monotonic()-start;report['peak_rss_kib']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss;save()
  finally:core.close()
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--seed',type=int,choices=(9531,9533),required=True);p.add_argument('--shape',type=int,nargs=2,default=(4,256));a=p.parse_args();torch.set_num_threads(1);run(a.seed,a.assets,a.out,tuple(a.shape))
