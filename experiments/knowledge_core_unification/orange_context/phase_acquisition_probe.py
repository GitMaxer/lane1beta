#!/usr/bin/env python3
"""Matched two-context acquisition: current-onset phase-projected native
waterfill vs own-state equal-budget direction sham. No target-derived input
or held fit. Fixed requested waves / two contexts and two wrappers. Peer A72
not duplicated.
"""
from __future__ import annotations
import argparse,json,random,tempfile,shutil,time,hashlib,traceback
from pathlib import Path
import numpy as np
import torch
import panel as rp
from shared_pins import PINNED
from shared_stable_bridge import StableBridge
from native_flat_scope import require,pin
from bridge_checkpoint import side_digest
from relation_acquisition import Experiment,A,AH,strict,slot_acquired
from phase_projected_credit import PhaseCredit
from bpe_input import BPECodec
from native_eval_probe import parity,evaluate_cached
from fast_state_digest import parity as digest_parity
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14

WITNESSES=A[:2];MODES=('phase_projected','phase_sham','phase_balanced')
def run(seed,assets,out,modes,waves,shape):
 random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);start=time.monotonic();codec=BPECodec(assets)
 pins={p:hashlib.sha256((Path(rp.__file__).parent/p).read_bytes()).hexdigest()for p in PINNED};require(pins==PINNED,'shared source pins')
 panel={q.source_id:q for q in rp.source_panel()};truth=rp.teacher_inventory(rp.source_panel(),rp.observed_facts())
 report=dict(status='in_progress',seed=seed,shape=shape,source_pins=pins,A=A,AH=AH,witnesses=WITNESSES,waves=waves,modes=modes,arms={});
 def save():out.write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n')
 save()
 with tempfile.TemporaryDirectory(prefix='orange10-phase-')as tmp:
  d=Path(tmp);target=d/'data'/'gpt2';target.mkdir(parents=True)
  for n in ('vocab.json','merges.txt'):shutil.copyfile(assets/n,target/n)
  core=ZiwagoPureSynapticDialogueOrganismV14(root=d,workers=1,cpu_threads=1,seed=seed,cortical_shape=tuple(shape),speech_representation='coincidence',collect_telemetry=False)
  try:
   core.life.cfg.language_full_window=True;core.life.cfg.ticks_per_token=3;core.apical_feedback_enabled=True;core.use_ngrams=False
   loop=core.spiking_language_loop;loop.ensure_tokens(tuple(sorted(core._id_to_token_raw)));require(len(loop.token_ids)==50257,'full vocab');loop.representation_updates_enabled=False;loop.mesh_synapse_updates_enabled=False
   for sid in (*A,*AH):
    q=panel[sid];ids=core.encode_text(q.prompt);a=truth[sid]['response'];t=core.encode_text(a);require(tuple(ids)==codec.tokens(q.raw)[0]and len(t)==1 and a.encode()not in q.raw and t[0]not in ids,'teacher absent from actual source')
   initial=core.export_runtime_state();root=data_sha256(initial);report['root_sha']=root;save()
   for mode in modes:
    core.load_runtime_state(initial,remove_missing_attributes=True,_transactional=False);require(pin(core)==root,'matched owner restore');bridge=StableBridge(core,'context');ex=Experiment(core,bridge,panel,truth,report,save);policy=PhaseCredit(mode);arm=dict(lessons=[],evaluations={},digest_parity={});report['arms'][mode]=arm;save()
    try:
     if 'baseline'not in report:
      report['baseline']=ex.evaluate(A+AH);audit,_,_=parity(ex,WITNESSES,max_tokens=1);report['cache_parity']=audit;report['witness_strategy']='native_cache'if audit['exact']and audit['cached_seconds']<audit['manual_seconds']else'manual';save()
     for wave in range(1,waves+1):
      for sid in A:
       side=side_digest(bridge);cache_stats=None
       if report['witness_strategy']=='native_cache':
        measured,cache_stats=evaluate_cached(ex,WITNESSES,features_for=WITNESSES,max_tokens=1);before=cache_stats['owner_sha'];require(cache_stats['sidecar_sha']==side,'cache source side changed')
       else:
        measured=ex.evaluate(WITNESSES,features_for=WITNESSES,max_tokens=1);before=ex.last_eval_owner;require(ex.last_eval_verified,'manual witness restore missing')
       require(side_digest(bridge)==side,'onset witness modified source sidecar');onsets=[];receipt=[]
       for source,r in measured.items():
        event=r['rows'][0];p=r['preparation'][0]
        if p['bound']and event['eventful']and 'feature'in event:
         row=dict(source=source,context=panel[source].context.literal,feature_sha=event['feature_sha'],feature=torch.tensor(event['feature'],dtype=loop.w_projector.dtype));onsets.append(row);receipt.append(dict(source=source,context=row['context'],owner=before,feature_sha=event['feature_sha'],feature=event['feature'],frame_ticks=event['frame_ticks'],score_sha=event['scores_sha'],source_bound=True))
       policy.onsets=onsets;policy.context=panel[sid].context.literal;l=ex.teach(sid,len(arm['lessons'])+1,policy);l.update(wave=wave,witness_owner=before,witness_sidecar=side,witnesses=receipt,witness_ticks=sum(v['ticks']for v in measured.values()),cache_stats=cache_stats);arm['lessons'].append(l);save()
      if wave%2==0 or wave==waves:
       audit=digest_parity(core) if report['cache_parity']['digest_parity']['exact'] else dict(exact=False,reason='borrowed digest not qualified at cold parity');arm['digest_parity'][str(wave)]=audit;require(audit['exact']or report['witness_strategy']=='manual','actual current owner full/reference digest mismatch');v=ex.evaluate(A+AH);arm['evaluations'][str(wave)]=v;save();print(seed,mode,wave,strict(v),flush=True)
     last=arm['evaluations'][str(waves)];arm['outcome']=dict(train=sum(last[s]['correct']for s in A),held=sum(last[s]['correct']for s in AH),slots=slot_acquired(last));save()
    except BaseException as e:
     arm['failure']=dict(kind=type(e).__name__,reason=str(e),traceback=traceback.format_exc());save();raise
    finally:
     bridge.close();ex.restore(initial,root);arm['root_restored']=True;save()
   report['status']='complete';report['seconds']=time.monotonic()-start;save()
  finally:core.close()
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--seed',type=int,required=True);p.add_argument('--modes',nargs='+',choices=MODES,default=('phase_projected','phase_sham'));p.add_argument('--waves',type=int,default=4);p.add_argument('--shape',type=int,nargs=2,default=(4,256));a=p.parse_args();torch.set_num_threads(1);run(a.seed,a.assets,a.out,tuple(a.modes),a.waves,a.shape)
