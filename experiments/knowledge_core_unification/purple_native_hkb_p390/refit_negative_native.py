"""Explicit refit counterfactual source class change, not automatic native grounding."""
import argparse,functools,hashlib,json,random
from pathlib import Path
from dataclasses import asdict
import numpy as np
from .alternative_native import FIX,ALT_SOURCE
from .composed_palette import ComposedMemory
from .resonance_alternatives import fit,read
from .composed_native import verify_consumers
from .hkb_native import cue,tsha,FORMS
from .exposed_requal import sha
from .prospective_32 import SEEDS,RUNTIMES
from ..purple_hmt_native_qualification_p367.birth import ASSETS,OLD,OLD_HELD,A,B,saved_json
from tools.probes.prepare_wave42_source_qualification import runtime_package_sha256
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.organism.flat import ExternalEvaluationBackupCache
NA=('stock','hd256-refuse','hd512-refuse','flat-refuse')
ARM=('stock','hd256-obsidian','hd512-obsidian','flat-obsidian','sham-obsidian','hd256-onyx','hd512-onyx','flat-onyx','sham-onyx')

def run(core,torch,owner_pin,seed,runtime,prior):
 cls=type(core);owner=core.spiking_language_loop;lcls=type(owner);ctx0=cls.evaluation_context;pole0=cls.compute_clause_attractor_poles;present0=cls._present_language_window;pred0=lcls.predict
 cache=ExternalEvaluationBackupCache();trace=[];scores=[];applications=[];active=None
 def digest():return data_sha256(core.export_runtime_state(reuse_tensors=True,versions={}))
 def rngpin():
  n=np.random.get_state();return(hashlib.sha256(repr(random.getstate()).encode()).hexdigest(),tsha(torch.random.get_rng_state()),hashlib.sha256(repr((n[0],n[2:])).encode()+n[1].tobytes()).hexdigest())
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
  if self is not core or active is None or prompt!=active['prompt']or active['vector']is None:return rows
  if len(rows)!=1:applications.append(dict(status='multiple_poles',count=len(rows)));return rows
  base=rows[0];proto=torch.tensor(active['vector'],dtype=base.dtype,device=base.device);out,stats=cue(base,proto,active['arm'].startswith('sham'),torch)
  c=active['candidate'];r=active['receipt'];applications.append(dict(status='counterfactual_probe',candidate_id=c['id'],candidate_source=c['source'],target_proof=r['target_proof'],roster_sha=r['roster_sha'],theta_sha=r['theta_sha'],current_candidate_proof=c['current_proof'],native_input=stats,selected_authoritative=False,execution_permitted=False))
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
 pin=digest();rp=rngpin();W=matrices();assert pin==owner_pin and W==prior['global_matrix_sha']
 mem={w:ComposedMemory.initial(w)for w in (256,512)}
 for m in mem.values():assert m.writes((('cobalt','visible',56,0),('cobalt','infrared',8,0))).status=='source_and_memory_current'
 results=[];states=[];changes=[];cls.evaluation_context=ctx;cls.compute_clause_attractor_poles=poles;cls._present_language_window=present;lcls.predict=predict
 try:
  def vectorize(phrase):
   v=torch.stack([core.get_vec64(t)for t in core.encode_text(phrase)]).sum(0);v=(v/v.norm()).detach().cpu();assert v.dtype==torch.float32 and v.shape==(64,)
   return tuple(float(x)for x in v)
  with core.evaluation_context():old_theta={w:fit(mem[w],FIX,vectorize)for w in mem}
  assert digest()==pin and rngpin()==rp and matrices()==W
  old_hash={w:t.fingerprint for w,t in old_theta.items()}
  def proto_hash(theta):return {w:{e.subject:tsha(torch.tensor(e.vector,dtype=torch.float32))for e in t.exemplars}for w,t in theta.items()}
  old_vectors=proto_hash(old_theta)
  assert {str(w):h for w,h in old_hash.items()}==prior['theta_hash']and {str(w):v for w,v in old_vectors.items()}==prior['source_prototypes']
  theta=old_theta;hashes=old_hash;new_theta=None;new_hash=None
  def exact_theta():return all(old_theta[w].fingerprint==h for w,h in old_hash.items())and (new_theta is None or all(new_theta[w].fingerprint==h for w,h in new_hash.items()))
  def source(arm,s,c):
   if arm=='stock'or s is None:return None,None,None
   w=512 if arm.startswith('hd512')else 256;kind,src=arm.split('-',1);m=mem[w];t=theta[w];before=m.pin()
   r=read(m,t,s,c,expected_theta_sha=hashes[w],flat=kind=='flat');assert m.pin()==before and not r['source_authority']and not r['execution_permitted']
   candidate=None;v=None
   if src!='refuse':
    candidates=[x for x in r['alternatives']if x['source']==src and x['current_stable']]
    if r['status']=='separate_current_resonances'and len(candidates)==1:
     candidate=candidates[0];v=candidate['vector'];assert r['selected']is None
   r=dict(r);r['selected_vector_sha']=None if r['selected_vector']is None else tsha(torch.tensor(r['selected_vector'],dtype=torch.float32));del r['selected_vector']
   r['alternatives']=tuple({k:v for k,v in x.items()if k!='vector'}|dict(vector_sha=tsha(torch.tensor(x['vector'],dtype=torch.float32)))for x in r['alternatives'])
   if candidate is not None:candidate=next(x for x in r['alternatives']if x['id']==candidate['id'])
   return r,v,candidate
  def trial(phase,group,prompt,target,arm,*,s=None,c=None,form=None):
   nonlocal active
   assert digest()==pin and rngpin()==rp and matrices()==W and exact_theta()
   r,v,candidate=source(arm,s,c);active=dict(prompt=prompt,arm=arm,vector=v,candidate=candidate,receipt=r);trace.clear();scores.clear();applications.clear();start=int(core.chemistry.tick)
   with core.evaluation_context():
    resp=core.pure_neural_generate_response(prompt,max_tokens=2,use_ngrams=False,beam_width=1,branch_factor=1,release_adaptation=False);ticks=int(core.chemistry.tick)-start
   active=None;assert digest()==pin and rngpin()==rp and matrices()==W and exact_theta()
   expected=core.encode_text(target)if target is not None else None;actual=resp.get('selected_surface_token_ids',[]);eos=bool(resp.get('stopped_by_learned_eos'));used=any(x['status']=='counterfactual_probe'for x in applications)
   if v is None:assert not used
   row=dict(phase=phase,group=group,subject=s,context=c,form=form,source=hashlib.sha256(prompt.encode()).hexdigest(),arm=arm,source_receipt=r,probe_applied=used,applications=list(applications),window_trace=list(trace),score_trace=list(scores),target=expected,actual=actual,eos=eos,correct=expected is not None and actual==expected and eos,content_exact=expected is not None and actual==expected,finish=resp.get('generation_finish_reason'),physical_ticks=ticks,selected_authoritative=False,execution_permitted=False)
   results.append(row);print(phase,group,s,c,arm,used,row['correct'],row['finish'],ticks,flush=True)
  def old(phase):
   for g,rs in [('old',OLD+OLD_HELD),('A',A),('B',B)]:
    for prompt,target in rs:trial(phase,g,prompt,target,'stock')
  def state(phase):
   for w,m in mem.items():
    epoch,generation=m.pin();states.append(dict(width=w,phase=phase,epoch=epoch,generation=generation,theta_sha=hashes[w]))
  old('initial')
  k={(r['group'],r['source']):r for r in prior['results']if r['phase']=='initial'and r['group']in ('old','A','B')and r['arm']=='stock'}
  def tr(r):return(r['actual'],r['eos'],r['finish'],r['score_trace'],r['window_trace'],r['physical_ticks'])
  initial_exact=len(results)==18 and len(k)==18 and all(tr(r)==tr(k[r['group'],r['source']])for r in results)
  if initial_exact:
   for w,m in mem.items():
    ch=m.writes((('onyx','visible',8,1),('amber','visible',8,1)));assert ch.status=='source_and_memory_current'and not ch.execution_permitted;changes.append(dict(width=w,receipt=asdict(ch)))
   state('stale')
   for f,template in enumerate(FORMS):
    for arm in NA:trial('stale','negative',template.format('amber','visible'),None,arm,s='amber',c='visible',form=f)
   # Explicit refit after valid source/target revision, not silent mutation.
   with core.evaluation_context():new_theta={w:fit(mem[w],FIX,vectorize)for w in mem}
   new_hash={w:t.fingerprint for w,t in new_theta.items()}
   assert new_hash!=old_hash and proto_hash(new_theta)==old_vectors and digest()==pin and rngpin()==rp and matrices()==W
   theta=new_theta;hashes=new_hash;state('refit')
   for c in ('visible','infrared'):
    for f,template in enumerate(FORMS):
     for arm in ARM:trial('refit','low',template.format('amber',c),'black',arm,s='amber',c=c,form=f)
   old('final')
  assert digest()==pin and rngpin()==rp and matrices()==W and exact_theta()
  return dict(scope='explicit source refit negative-control; separate probes no authority',source_authority=False,execution_permitted=False,seed=seed,runtime=runtime,native_state_pin=pin,global_matrix_sha=W,global_matrix_exact=True,old_theta_hash=old_hash,new_theta_hash=new_hash,source_vectors=old_vectors,source_vectors_exact_after_refit=new_theta is not None and proto_hash(new_theta)==old_vectors,initial_old_exact=initial_exact,changes=changes,states=states,physical_ticks=sum(r['physical_ticks']for r in results),results=results)
 finally:
  active=None;cls.evaluation_context=ctx0;cls.compute_clause_attractor_poles=pole0;cls._present_language_window=present0;lcls.predict=pred0;cache.close()
def main():
 import torch,ziwago
 from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
 p=argparse.ArgumentParser()
 for n in ('root','assets','checkpoint','qualification','manifest','confirmation','alternative-evidence','out'):p.add_argument('--'+n,type=Path,required=True)
 a=p.parse_args();q=json.loads(a.qualification.read_text());m=json.loads(a.manifest.read_text());b=json.loads(a.confirmation.read_text());prior=json.loads(a.alternative_evidence.read_text())
 seed=q['seed'];runtime=runtime_package_sha256(a.root)
 assert seed in SEEDS and q['arm']in RUNTIMES and runtime==RUNTIMES[q['arm']]and list(runtime)==q['runtime']==m['runtime']==prior['runtime']
 assert Path(ziwago.__file__).resolve().parents[1]==a.root.resolve();verify_consumers(a.root)
 assert sha(a.root/'experiments/knowledge_core_unification/purple_native_hkb_p390/resonance_alternatives.py')==ALT_SOURCE
 assert q['qualified']and q['panels'][-1]['scores']=={'old':6,'monitor':6}and m['seed']==seed==prior['seed']and q['arm']==prior['birth_arm']==m['arm']
 assert sha(a.qualification)==m['outcome_sha']and sha(a.confirmation)==m['confirmation_sha']==q['confirmation_sha']and sha(a.checkpoint)==m['snapshot_sha']
 assert q['final_pin']==m['owner_pin']==prior['native_state_pin']==b['panels'][-1]['pin']and prior['global_matrix_exact']and prior['initial_old_exact']and len(prior['results'])==142
 for f,h in ASSETS.items():assert sha(a.assets/'data/gpt2'/f)==h
 torch.set_num_threads(1);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
 core=Flat(a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
 try:
  obj=torch.load(a.checkpoint,map_location='cpu',weights_only=False);pin=obj['pin']
  assert obj['seed']==seed and pin==q['final_pin']and data_sha256(obj['state'])==pin
  core.load_runtime_state(obj['state'],remove_missing_attributes=True,_transactional=False)
  torch.random.set_rng_state(obj['torch']);np.random.set_state(obj['numpy']);random.setstate(obj['random']);del obj
  assert data_sha256(core.export_runtime_state(reuse_tensors=True,versions={}))==pin
  result=run(core,torch,pin,seed,runtime,prior);result['prior_alternative_sha']=sha(a.alternative_evidence);saved_json(a.out,result)
 finally:core.close()
if __name__=='__main__':main()
