"""Actual native free response from current HKB 2/3-hop read proposal.
No inference source write, forced output, runtime activation or private state publication.
"""
import argparse,functools,hashlib,json,random
from pathlib import Path
from dataclasses import asdict
import numpy as np
from .composed_palette import ComposedMemory,ALIAS_ACQUIRE,ALIAS_REVISE,FIXTURES,compose
from .source_calibration import fit
from .hkb_native import cue,tsha,manifest_verify,ARMS,FORMS
from .exposed_requal import sha
from .prospective_32 import SEEDS,RUNTIMES
from ..purple_hmt_native_qualification_p367.birth import ASSETS,OLD,OLD_HELD,A,B,saved_json
from tools.probes.prepare_wave42_source_qualification import runtime_package_sha256
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.organism.flat import ExternalEvaluationBackupCache
COMPOSITION_CONSUMERS='dda0999dbb3def375a198f3c314dbdc955468315c471122ee21ab4b7be853199'
BASE=(('cobalt','visible',1,'high'),('cobalt','infrared',1,'low'),('indigo','visible',1,'low'),('silver','visible',2,'high'),('violet','visible',1,'high'))
REVISED=(('cobalt','visible',1,'low'),('cobalt','infrared',1,'low'),('indigo','visible',1,'low'),('silver','visible',2,'low'),('violet','visible',1,None))
CONFLICT=(('cobalt','visible',1,None),('cobalt','infrared',1,'low'),('indigo','visible',1,'low'),('silver','visible',2,None))
NEG=(('teal','visible',1,0,False),('teal','visible',1,1,False),('cobalt','uv',1,0,False),('silver','visible',1,0,False),('cobalt','visible',1,0,True))

def verify_consumers(root):
 manifest_verify(root)
 d=json.loads((root/'COMPOSITION_CONSUMERS.json').read_text());files=d['files']
 assert len(files)==d['source_count'] and hashlib.sha256(json.dumps(files,sort_keys=True,separators=(',',':')).encode()).hexdigest()==COMPOSITION_CONSUMERS
 for p,h in files.items():assert sha(root/p)==h

def run(core,torch,owner_pin,seed,runtime,prior):
 cls=type(core);owner=core.spiking_language_loop;lcls=type(owner)
 ctx0=cls.evaluation_context;pole0=cls.compute_clause_attractor_poles;present0=cls._present_language_window;pred0=lcls.predict
 cache=ExternalEvaluationBackupCache();trace=[];scores=[];applications=[];active=None
 def digest():return data_sha256(core.export_runtime_state(reuse_tensors=True,versions={}))
 def rngpin():
  n=np.random.get_state();return (hashlib.sha256(repr(random.getstate()).encode()).hexdigest(),tsha(torch.random.get_rng_state()),hashlib.sha256(repr((n[0],n[2:])).encode()+n[1].tobytes()).hexdigest())
 def matrices():
  out={'projector':owner.w_projector,'sdr_projection':core.vsa_encoder.w_proj,'router':core.moe_cortex.w_router,'mesh_zone':core.moe_cortex.synaptic_mesh.zone_connection_weights,'mesh_rec':core.moe_cortex.synaptic_mesh.recurrent_connection_weights}
  for i,col in enumerate(core.moe_cortex.columns):
   for name in ('w_ff','w_fb','w_rec'):
    syn=getattr(col,name)
    for k in ('w_slow','w_fast'):out[f'{i}:{name}:{k}']=getattr(syn,k)
   for k in ('w_syn','w_apical_gate'):
    if hasattr(col.dendrite,k):out[f'{i}:dendrite:{k}']=getattr(col.dendrite,k)
  return data_sha256(out)
 @functools.wraps(ctx0)
 def ctx(self,*args,**kw):
  if self is core:kw['external_backup_cache']=cache;kw['strict_content']=True
  return ctx0(self,*args,**kw)
 @functools.wraps(pole0)
 def poles(self,prompt,*args,**kw):
  rows=pole0(self,prompt,*args,**kw)
  if self is not core or active is None or prompt!=active['prompt'] or active['vector'] is None:return rows
  if len(rows)!=1:applications.append(dict(status='multiple_poles',count=len(rows)));return rows
  base=rows[0];proto=torch.tensor(active['vector'],dtype=base.dtype,device=base.device)
  out,stats=cue(base,proto,active['arm']=='sham',torch)
  applications.append(dict(status='applied',value=active['receipt']['value'],composed_proof=active['receipt']['proof'],source_request_sha=active['receipt']['request_sha'],theta_sha=active['receipt']['theta_sha'],native_input=stats,source_authority=False,execution_permitted=False))
  return [out]
 @functools.wraps(present0)
 def present(self,x,*args,**kw):
  out=present0(self,x,*args,**kw)
  if self is core:
   frames=tuple(out.zone_event_frames);masks=[owner._final_zonal_source_mask(f)for f in frames if getattr(f,'mesh_activity',None)is not None]
   trace.append(dict(input_sha=tsha(x),physical_frames=len(frames),event=any(bool(m.any())for m in masks if isinstance(m,torch.Tensor))))
  return out
 @functools.wraps(pred0)
 def predict(self,*args,**kw):
  out=pred0(self,*args,**kw)
  if self is owner:scores.append(dict(scores_sha=tsha(out),count=int(out.numel()),event=bool(owner.last_spike_nonzero),winner=int(out.argmax())))
  return out
 pin=digest();rp=rngpin();W=matrices();assert pin==owner_pin
 mem={w:ComposedMemory.initial(w)for w in (256,512)};frozen=ComposedMemory.initial(256);results=[];changes=[];states=[]
 cls.evaluation_context=ctx;cls.compute_clause_attractor_poles=poles;cls._present_language_window=present;lcls.predict=predict
 try:
  with core.evaluation_context():
   def vectorize(phrase):
    v=torch.stack([core.get_vec64(t)for t in core.encode_text(phrase)]).sum(0);v=(v/v.norm()).detach().cpu()
    assert v.dtype==torch.float32 and v.shape==(64,)
    return tuple(float(x)for x in v)
   theta={w:fit(mem[w],FIXTURES,vectorize)for w in mem};frozen_theta=fit(frozen,FIXTURES,vectorize)
  assert digest()==pin and rngpin()==rp and matrices()==W
  theta_hash={w:t.fingerprint for w,t in theta.items()};fh=frozen_theta.fingerprint
  proto_hash={w:{k:tsha(torch.tensor(v,dtype=torch.float32))for k,v in t.prototypes}for w,t in theta.items()}
  assert all(h==prior['source_prototypes']for h in proto_hash.values())
  def frozen_theta_exact():return all(theta[w].fingerprint==h for w,h in theta_hash.items())and frozen_theta.fingerprint==fh
  def memory_receipt(phase):
   for w,m in mem.items():
    epoch,generation=m.pin();p=m.interface.gate.issued.memory.blocks
    states.append(dict(width=w,phase=phase,epoch=epoch,generation=generation,theta_sha=theta_hash[w],signal_bytes=sum(len(x.signal)for x in p),page_signal_sha=[hashlib.sha256(x.signal).hexdigest()for x in p]))
  def evidence(arm,subject,context,hops,uncertain):
   if arm=='stock' or subject is None:return None,None
   w=512 if arm=='hd512' else 256;mm=frozen if arm=='frozen' else mem[w];tt=frozen_theta if arm=='frozen' else theta[w];h=fh if arm=='frozen' else theta_hash[w];before=mm.pin()
   r=compose(mm,tt,h,subject,context,hops,flat=arm=='flat',uncertain=uncertain);assert mm.pin()==before and not r['source_authority'] and not r['execution_permitted']
   v=r.pop('vector');r['vector_sha']=None if v is None else tsha(torch.tensor(v,dtype=torch.float32))
   return r,v
  def trial(phase,group,prompt,target,arm,*,subject=None,context=None,hops=None,uncertain=False,form=None):
   nonlocal active
   assert digest()==pin and rngpin()==rp and matrices()==W and frozen_theta_exact()
   receipt,v=evidence(arm,subject,context,hops,uncertain)
   active=dict(prompt=prompt,arm=arm,vector=v,receipt=receipt);applications.clear();trace.clear();scores.clear()
   start=int(core.chemistry.tick)
   with core.evaluation_context():
    resp=core.pure_neural_generate_response(prompt,max_tokens=2,use_ngrams=False,beam_width=1,branch_factor=1,release_adaptation=False);ticks=int(core.chemistry.tick)-start
   active=None;assert digest()==pin and rngpin()==rp and matrices()==W and frozen_theta_exact()
   expected=core.encode_text(target)if target is not None else None;actual=resp.get('selected_surface_token_ids',[]);eos=bool(resp.get('stopped_by_learned_eos'));used=any(x['status']=='applied'for x in applications)
   if v is None:assert not used
   row=dict(phase=phase,group=group,subject=subject,context=context,alias_hops=hops,uncertain=uncertain,form=form,source=hashlib.sha256(prompt.encode()).hexdigest(),arm=arm,source_receipt=receipt,cue_applied=used,applications=list(applications),window_trace=list(trace),score_trace=list(scores),target=expected,actual=actual,eos=eos,correct=expected is not None and actual==expected and eos,content_exact=expected is not None and actual==expected,finish=resp.get('generation_finish_reason'),physical_ticks=ticks)
   results.append(row);print(phase,group,subject,context,hops,arm,used,row['content_exact'],eos,row['finish'],ticks,flush=True)
  def old_panel(phase):
   for g,rs in [('old',OLD+OLD_HELD),('A',A),('B',B)]:
    for prompt,target in rs:trial(phase,g,prompt,target,'stock')
  def compare_initial_old():
   keys={(r['group'],r['source']):r for r in prior['results']if r['phase']=='initial' and r['group']in ('old','A','B') and r['arm']=='stock'}
   assert len(keys)==18
   def traj(r):return (r['actual'],r['eos'],r['finish'],r['score_trace'],r['window_trace'],r['physical_ticks'])
   return len(results)==18 and all(traj(r)==traj(keys[(r['group'],r['source'])])for r in results)
  def positive_panel(phase,rows):
   for subject,context,hops,label in rows:
    target='white' if label=='high' else 'black' if label=='low' else None
    for f,template in enumerate(FORMS):
     for arm in ARMS:trial(phase,'new',template.format(subject,context),target,arm,subject=subject,context=context,hops=hops,form=f)
  def negative_panel(phase):
   for subject,context,hops,form,uncertain in NEG:
    prompt='If the cobalt lamp in visible light were known, what color would it be?' if uncertain else FORMS[form].format(subject,context)
    for arm in ARMS:trial(phase,'negative',prompt,None,arm,subject=subject,context=context,hops=hops,uncertain=uncertain,form=form)
  def change(w,phase,receipt):
   assert receipt.status=='source_and_memory_current' and not receipt.execution_permitted
   changes.append(dict(width=w,phase=phase,receipt=asdict(receipt)))
  memory_receipt('initial');old_panel('initial');initial_exact=compare_initial_old()
  if initial_exact:
   positive_panel('initial',BASE)
   for w,m in mem.items():change(w,'acquire',m.aliases(ALIAS_ACQUIRE))
   memory_receipt('acquire');positive_panel('acquire',BASE);negative_panel('acquire');old_panel('acquire')
   for w,m in mem.items():change(w,'revise',m.aliases(ALIAS_REVISE));change(w,'revoke',m.revoke_alias('violet','visible'))
   memory_receipt('revise_revoke');positive_panel('revise',REVISED);negative_panel('revise');old_panel('revise')
   for w,m in mem.items():change(w,'conflict',m.conflict_alias('cobalt','visible','amber'))
   memory_receipt('conflict');positive_panel('conflict',CONFLICT);old_panel('conflict')
  assert digest()==pin and rngpin()==rp and matrices()==W and frozen_theta_exact()
  return dict(scope='actual native composed source-candidate geometry cue, no observed composed fact or action permission',source_authority=False,execution_permitted=False,seed=seed,runtime=runtime,native_state_pin=pin,global_matrix_sha=W,global_matrix_exact=True,theta_hash=theta_hash,source_prototypes=proto_hash,initial_old_exact=initial_exact,physical_ticks=sum(r['physical_ticks']for r in results),changes=changes,memory_states=states,results=results)
 finally:
  active=None;cls.evaluation_context=ctx0;cls.compute_clause_attractor_poles=pole0;cls._present_language_window=present0;lcls.predict=pred0;cache.close()

def main():
 import torch,ziwago
 from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
 p=argparse.ArgumentParser()
 for n in ('root','assets','checkpoint','qualification','confirmation','direct-evidence','direct-requalification','out'):p.add_argument('--'+n,type=Path,required=True)
 p.add_argument('--checkpoint-sha',required=True);a=p.parse_args()
 q=json.loads(a.qualification.read_text());b=json.loads(a.confirmation.read_text());prior=json.loads(a.direct_evidence.read_text());r=json.loads(a.direct_requalification.read_text())
 seed=q['seed'];runtime=runtime_package_sha256(a.root)
 assert seed in SEEDS and q['arm'] in RUNTIMES and runtime==RUNTIMES[q['arm']] and list(runtime)==q['runtime']==prior['runtime']==r['runtime']
 assert Path(ziwago.__file__).resolve().parents[1]==a.root.resolve();verify_consumers(a.root)
 assert q['qualified'] and q['panels'][-1]['scores']=={'old':6,'monitor':6} and q['panels'][-1]['wave']==32
 assert r['qualified_fresh_owner'] and r['repeat_rows_exact'] and r['seed']==seed==prior['seed'] and prior['birth_arm']==q['arm']
 assert prior['qualification_receipt_sha']==sha(a.direct_requalification) and q['confirmation_sha']==sha(a.confirmation)
 assert q['final_pin']==r['owner_pin']==prior['native_state_pin']==b['panels'][-1]['pin'] and sha(a.checkpoint)==a.checkpoint_sha
 assert prior['global_matrix_exact'] and len(prior['results'])==210
 for f,h in ASSETS.items():assert sha(a.assets/'data/gpt2'/f)==h
 torch.set_num_threads(1);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
 core=Flat(a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
 try:
  obj=torch.load(a.checkpoint,map_location='cpu',weights_only=False);pin=obj['pin']
  assert obj['seed']==seed and pin==q['final_pin'] and data_sha256(obj['state'])==pin
  core.load_runtime_state(obj['state'],remove_missing_attributes=True,_transactional=False)
  torch.random.set_rng_state(obj['torch']);np.random.set_state(obj['numpy']);random.setstate(obj['random']);del obj
  assert data_sha256(core.export_runtime_state(reuse_tensors=True,versions={}))==pin
  report=run(core,torch,pin,seed,runtime,prior);report.update(birth_arm=q['arm'],direct_evidence_sha=sha(a.direct_evidence),source_consumers=COMPOSITION_CONSUMERS)
  saved_json(a.out,report)
 finally:core.close()
if __name__=='__main__':main()
