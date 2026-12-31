"""Matched native training on current observed-source route, no output injection."""
from pathlib import Path
import argparse,random,json,time,tempfile,shutil,hashlib,traceback
from unittest.mock import patch
import numpy as np
import torch
import panel as rp
from shared_pins import PINNED
from shared_stable_bridge import StableBridge
from native_flat_scope import require,pin
from relation_acquisition import Experiment,A,AH,B,BH,strict
from bpe_input import BPECodec
from local_margin_credit import CreditPolicy
from native_involution_map import NativeInvolution,MODES,rebase_common
from native_dht_physical_audit import audit as audit_dht
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14

def baseline_capture(ex,sids):
 c=ex.core;bridge=ex.bridge;original=c._language_token_components;records={}
 def capture(*args,**kw):
  rep=original(*args,**kw);heads,frame,_,ids=rep;logits=heads.get('mesh_decoder',heads.get('spiking'));call=bridge.active
  require(call is not None and logits.numel()==len(ids)==50257,'actual baseline full-vocabulary capture')
  key=(call.source_id,tuple(call.prefix),int(call.pos));records.setdefault(key,[]).append(logits.detach().cpu().contiguous().clone());return rep
 with patch.object(c,'_language_token_components',capture):result=ex.evaluate(sids,features_for=sids)
 return result,records

def compare_baseline(reference,current,reference_result,result,sids):
 a={k:v for k,v in reference.items()if k[0]in sids};b={k:v for k,v in current.items()if k[0]in sids}
 keys_exact=a.keys()==b.keys();shapes_equal=keys_exact;count=exact=winners=0;worst=0.
 for k in a.keys()&b.keys():
  if len(a[k])!=len(b[k]):shapes_equal=False;continue
  for x,y in zip(a[k],b[k]):
   if x.shape!=y.shape:shapes_equal=False;continue
   count+=1;exact+=int(torch.equal(x,y));winners+=int(x.argmax()==y.argmax());worst=max(worst,float((x-y).abs().max()))
 behavior=all((reference_result[s]['output'],reference_result[s]['finish'],reference_result[s]['ticks'],[r['eventful']for r in reference_result[s]['rows']])==(result[s]['output'],result[s]['finish'],result[s]['ticks'],[r['eventful']for r in result[s]['rows']])for s in sids)
 return dict(keys_exact=keys_exact,shapes_equal=shapes_equal,rows=count,exact_rows=exact,identical_winners=winners,max_abs_difference=worst,behavior_ticks_event_parity=behavior,qualified=bool(keys_exact and shapes_equal and count>0 and winners==count and worst<=2e-6 and behavior))

def run(seed,assets,out,modes,waves,b_waves,shape):
 random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);start=time.monotonic();codec=BPECodec(assets)
 pins={p:hashlib.sha256((Path(rp.__file__).parent/p).read_bytes()).hexdigest()for p in PINNED};require(pins==PINNED,'shared source pins')
 panel={q.source_id:q for q in rp.source_panel()};truth=rp.teacher_inventory(rp.source_panel(),rp.observed_facts())
 report=dict(status='in_progress',seed=seed,shape=shape,source_pins=pins,A=A,AH=AH,B=B,BH=BH,modes=modes,waves=waves,b_waves=b_waves,arms={})
 def save():
  p=out.with_suffix('.tmp');p.write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n');p.replace(out)
 save()
 with tempfile.TemporaryDirectory(prefix='orange-hdc-native-involution-')as tmp:
  d=Path(tmp);target=d/'data'/'gpt2';target.mkdir(parents=True)
  for n in ('vocab.json','merges.txt'):shutil.copyfile(assets/n,target/n)
  core=ZiwagoPureSynapticDialogueOrganismV14(root=d,workers=1,cpu_threads=1,seed=seed,cortical_shape=tuple(shape),speech_representation='coincidence',collect_telemetry=False)
  try:
   core.life.cfg.language_full_window=True;core.life.cfg.ticks_per_token=3;core.apical_feedback_enabled=True;core.use_ngrams=False
   loop=core.spiking_language_loop;loop.ensure_tokens(tuple(sorted(core._id_to_token_raw)));require(len(loop.token_ids)==50257,'full vocab');loop.representation_updates_enabled=False;loop.mesh_synapse_updates_enabled=False
   for sid in (*A,*AH,*B,*BH):
    q=panel[sid];ids=core.encode_text(q.prompt);answer=truth[sid]['response'];t=core.encode_text(answer);require(tuple(ids)==codec.tokens(q.raw)[0]and len(t)==1 and answer.encode()not in q.raw and t[0]not in ids,'teacher absent from actual observed source')
   initial=core.export_runtime_state();root=data_sha256(initial);report['root_sha']=root;save();raw_baseline=None;raw_result=None
   for mode in modes:
    core.load_runtime_state(initial,remove_missing_attributes=True,_transactional=False);require(pin(core)==root,'matched owner restore');bridge=StableBridge(core,'context');ex=Experiment(core,bridge,panel,truth,report,save);policy=CreditPolicy('waterfill',cap=256);arm=dict(lessons=[],evaluations={});report['arms'][mode]=arm
    if mode=='inv_shared':arm['initial_rebase']=rebase_common(core)
    else:arm['initial_rebase']=None
    save()
    try:
     m=NativeInvolution(core,bridge,mode)
     with m.scope():
      arm['evaluations']['0'],capture=baseline_capture(ex,A+AH+B+BH);arm['map_receipts']=m.summary
      if mode=='raw':raw_baseline=capture;raw_result=arm['evaluations']['0']
      elif raw_baseline is not None:
       scopes=A+AH+B+BH if mode=='inv_shared'else tuple(s for s in A+AH+B+BH if panel[s].context.literal==rp.CONTEXTS[0]);arm['baseline_control_audit']=compare_baseline(raw_baseline,capture,raw_result,arm['evaluations']['0'],set(scopes))
      del capture;save()
      for label,sids,limit in (('A',A,waves),('B',B,b_waves)):
       for wave in range(1,limit+1):
        for sid in sids:
         row=ex.teach(sid,len(arm['lessons'])+1,policy);row.update(phase=label,wave=wave);arm['lessons'].append(row);save()
        if wave==limit or (label=='A'and wave%2==0)or(label=='B'and wave==1):
         result=ex.evaluate(A+AH+B+BH,features_for=A+AH+B+BH);arm['evaluations'][label+str(wave)]=result;save();print(seed,mode,label,wave,strict(result),flush=True)
      last=arm['evaluations'][('B'+str(b_waves))if b_waves else ('A'+str(waves))];arm['native_dht']=audit_dht(core);arm['outcome']={k:sum(last[s]['correct']for s in v)for k,v in (('A',A),('AH',AH),('B',B),('BH',BH))};save()
     if mode=='inv_typed':
      swapped=NativeInvolution(core,bridge,mode,dict(zip(rp.CONTEXTS,rp.CONTEXTS[::-1])))
      with swapped.scope():arm['swapped']=ex.evaluate(A+AH+B+BH,features_for=A+AH+B+BH)
      repeated=NativeInvolution(core,bridge,mode)
      with repeated.scope():arm['repeat']=ex.evaluate(A+AH+B+BH,features_for=A+AH+B+BH)
      require(arm['repeat']==last,'actual unmodified source recurrence mismatch');arm['swap_receipts']=swapped.summary;arm['repeat_exact']=True;save()
     # Source negatives: observe raw output without training on fabricated target.
     # Use the same read-only evaluator, independent placeholder for scoring only.
     neg=tuple(q.source_id for q in panel.values() if q.split=='negative' and q.operation=='partner');old_truth=ex.teacher;ex.teacher={**truth,**{sid:{'response':'unknown'}for sid in neg}}
     try:
      nscope=NativeInvolution(core,bridge,mode)
      with nscope.scope():arm['negative']=ex.evaluate(neg,max_tokens=3)
      arm['negative_map_receipts']=nscope.summary
     finally:ex.teacher=old_truth
     save()
    except BaseException as e:
     arm['failure']=dict(kind=type(e).__name__,reason=str(e),traceback=traceback.format_exc());save();raise
    finally:
     bridge.close();ex.restore(initial,root);arm['root_restored']=True;save()
   report['status']='complete';report['seconds']=time.monotonic()-start;save()
  finally:core.close()
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--seed',type=int,required=True);p.add_argument('--modes',nargs='+',choices=MODES,default=MODES);p.add_argument('--waves',type=int,default=6);p.add_argument('--b-waves',type=int,default=3);p.add_argument('--shape',type=int,nargs=2,default=(4,256));a=p.parse_args();torch.set_num_threads(1);run(a.seed,a.assets,a.out,tuple(a.modes),a.waves,a.b_waves,tuple(a.shape))
