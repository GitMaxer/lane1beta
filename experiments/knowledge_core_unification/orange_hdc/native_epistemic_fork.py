"""Actual known owner fork: train explicit unknown through physical spiking only."""
from pathlib import Path
import argparse,random,json,time,tempfile,shutil,hashlib,traceback,copy
from unittest.mock import patch
import numpy as np
import torch
import panel as rp
from epistemic_panel import expand
from shared_pins import PINNED
from shared_stable_bridge import StableBridge,render
from native_flat_scope import require,pin,trace_pin
from pilot_scope import capture_bank
from relation_acquisition import Experiment,A,AH,B,BH,strict,EOS
from bpe_input import BPECodec
from local_margin_credit import CreditPolicy
from native_epistemic_map import NativeEpistemicMAP,MODES,ACTION_MODE
from bridge_checkpoint import BridgeCheckpoint,side_digest
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14
from ziwago.app.data import TokenizedDialogPair

UNKNOWN='unknown';C=('held-0-2-giver','held-1-2-giver')
def teach_unknown(ex,sid,index,policy,action_mode=False):
 c=ex.core;br=ex.bridge;loop=c.spiking_language_loop;q=ex.panel[sid];before=c.chemistry.tick;mark=len(policy.receipts);side=side_digest(br);bank=capture_bank(br.ro).digest();trace=trace_pin(br.ro);old=c.dialogue_writes_enabled
 response=ex.teacher[sid]['response'];require(response in ('identity','location','choose','verify','evidence')if action_mode else response==UNKNOWN,'explicit supervised negative action word')
 c.dialogue_writes_enabled=False
 try:
  with policy.scope(loop,EOS):
   with br.scope(sid,writing=False,route='source_fallback',source_policy='source_only')as call:
    w=c.train_wave_with_neuromodulator_reward([TokenizedDialogPair('research:orange-hdc-negative',c.encode_text(q.prompt),c.encode_text(response))],wave_idx=index,training_modules=['spiking'])
 finally:c.dialogue_writes_enabled=old
 require(not call.writes and len(w['pair_training_statuses'])==1 and w['module_updates']['dendritic_pairs']==0 and w['module_updates']['hippocampal_episodes']==0,'no semantic source writer in negative training')
 require(side_digest(br)==side and capture_bank(br.ro).digest()==bank and trace_pin(br.ro)==trace,'negative teacher mutated source bank/trace')
 return dict(sid=sid,ticks=c.chemistry.tick-before,native_status=w['pair_training_statuses'][0],credit=policy.receipts[mark:],source_side_unchanged=True,**render(call))

def run(seed,assets,out,a_waves,b_waves,neg_waves,shape,action_mode=False):
 random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);start=time.monotonic();codec=BPECodec(assets);pins={p:hashlib.sha256((Path(rp.__file__).parent/p).read_bytes()).hexdigest()for p in PINNED};require(pins==PINNED,'shared source pins')
 panel={q.source_id:q for q in rp.source_panel()};truth=rp.teacher_inventory(rp.source_panel(),rp.observed_facts());nt=tuple(q.source_id for q in panel.values()if q.split=='negative_train');nh=tuple(q.source_id for q in panel.values()if q.split in('negative','negative_held')and q.operation=='partner');known=A+AH+B+BH
 require(len(nt)==10 and len(nh)==8 and all(truth[s]['status']!='known'for s in nt+nh),'fixed negative source panel')
 if action_mode:
  from epistemic_action import teacher_word
  evaltruth={**truth,**{s:{'response':teacher_word(panel[s],truth[s]['status'])}for s in nt+nh}}
 else:evaltruth={**truth,**{s:{'response':UNKNOWN}for s in nt+nh}}
 report=dict(status='in_progress',seed=seed,shape=shape,source_pins=pins,A=A,AH=AH,B=B,BH=BH,C=C,negative_train=nt,negative_held=nh,a_waves=a_waves,b_waves=b_waves,negative_waves=neg_waves,known_lessons=[],known_evaluations={},arms={})
 if action_mode:report['explicit_teacher_action_words']={s:evaltruth[s]['response']for s in nt+nh}
 def save():p=out.with_suffix('.tmp');p.write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n');p.replace(out)
 save()
 with tempfile.TemporaryDirectory(prefix='orange-hdc-epistemic-')as tmp:
  d=Path(tmp);target=d/'data'/'gpt2';target.mkdir(parents=True)
  for n in ('vocab.json','merges.txt'):shutil.copyfile(assets/n,target/n)
  core=ZiwagoPureSynapticDialogueOrganismV14(root=d,workers=1,cpu_threads=1,seed=seed,cortical_shape=tuple(shape),speech_representation='coincidence',collect_telemetry=False)
  try:
   core.life.cfg.language_full_window=True;core.life.cfg.ticks_per_token=3;core.apical_feedback_enabled=True;core.use_ngrams=False;loop=core.spiking_language_loop;loop.ensure_tokens(tuple(sorted(core._id_to_token_raw)));require(len(loop.token_ids)==50257,'full vocab');loop.representation_updates_enabled=False;loop.mesh_synapse_updates_enabled=False
   for sid in known+C+nt+nh:
    q=panel[sid];ids=core.encode_text(q.prompt);answer=evaltruth[sid]['response'];t=core.encode_text(answer);require(tuple(ids)==codec.tokens(q.raw)[0]and len(t)==1 and answer.encode()not in q.raw and t[0]not in ids,'teacher absent from actual observed source')
   initial=core.export_runtime_state();root=data_sha256(initial);report['root_sha']=root;bridge=StableBridge(core,'context');ex=Experiment(core,bridge,panel,evaltruth,report,save);policy=CreditPolicy('waterfill',cap=256);m=NativeEpistemicMAP(core,bridge,'identity_context');save()
   try:
    with m.scope():
     report['known_evaluations']['0']=ex.evaluate(known+C+nh);save()
     for phase,sids,limit in(('A',A,a_waves),('B',B,b_waves)):
      for wave in range(1,limit+1):
       for sid in sids:
        l=ex.teach(sid,len(report['known_lessons'])+1,policy);l.update(phase=phase,wave=wave);report['known_lessons'].append(l);save()
       if wave==limit:
        report['known_evaluations'][phase+str(wave)]=ex.evaluate(known+C+nh);save();print(seed,'known',phase,wave,strict(report['known_evaluations'][phase+str(wave)]),flush=True)
    last=report['known_evaluations']['B'+str(b_waves)];report['known_map_receipts']=m.summary;cp=BridgeCheckpoint(core,bridge);report['fork_root']=dict(owner_sha=cp.owner,sidecar_sha=cp.side,bank_sha=cp.bank,trace_sha=cp.trace);save()
    if action_mode and not all(report['known_evaluations']['A'+str(a_waves)][s]['correct']for s in A+AH):
     report.update(status='complete',qualification='NO_COMMON_A_GATE');save();return
    for mode in (('epistemic',ACTION_MODE)if action_mode else MODES):
     start0=cp.restore();require(start0==report['fork_root'],'exact known fork');p=copy.deepcopy(policy);arm=dict(root=start0,lessons=[],evaluations={});report['arms'][mode]=arm;m0=NativeEpistemicMAP(core,bridge,mode)
     with m0.scope():
      before=ex.evaluate(known+C);require(before=={s:last[s]for s in known+C},'qualified known representation changed before negative training');arm['known_pre_exact']=True;arm['negative_zero']=ex.evaluate(nh);save()
      for wave in range(1,neg_waves+1):
       for sid in nt:
        l=teach_unknown(ex,sid,len(report['known_lessons'])+len(arm['lessons'])+1,p,action_mode);l.update(wave=wave);arm['lessons'].append(l);save()
       r=ex.evaluate(known+C+nt+nh,features_for=known+nh);arm['evaluations']['N'+str(wave)]=r;save();print(seed,mode,'negative',wave,'known',sum(r[s]['correct']for s in known),'held unknown',sum(r[s]['correct']for s in nh),flush=True)
     arm['map_receipts']=m0.summary;final=arm['evaluations']['N'+str(neg_waves)];prior=[s for s in known if last[s]['correct']];arm['outcome']=dict(known_previous=len(prior),known_retained=sum(final[s]['correct']for s in prior),known_all=sum(final[s]['correct']for s in known),qualified_untrained_C=sum(final[s]['correct']for s in C),negative_train=sum(final[s]['correct']for s in nt),negative_held=sum(final[s]['correct']for s in nh));arm['fork_restored']=cp.restore();require(arm['fork_restored']==report['fork_root'],'exact known root restore');save()
    report['status']='complete'
   except BaseException as e:report['failure']=dict(kind=type(e).__name__,reason=str(e),traceback=traceback.format_exc());save();raise
   finally:bridge.close();ex.restore(initial,root);report['root_restored']=True;report['seconds']=time.monotonic()-start;save()
  finally:core.close()
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--seed',type=int,required=True);p.add_argument('--a-waves',type=int,default=6);p.add_argument('--b-waves',type=int,default=3);p.add_argument('--negative-waves',type=int,default=2);p.add_argument('--shape',type=int,nargs=2,default=(4,256));p.add_argument('--action-namespace',action='store_true');a=p.parse_args();torch.set_num_threads(1);original=rp.source_panel
 with patch.object(rp,'source_panel',lambda:expand(original)):run(a.seed,a.assets,a.out,a.a_waves,a.b_waves,a.negative_waves,tuple(a.shape),a.action_namespace)
