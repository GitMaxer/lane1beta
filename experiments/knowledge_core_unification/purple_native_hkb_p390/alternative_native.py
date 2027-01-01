"""Actual separate alternative native probes, no authoritative selection or averaging."""
import argparse,functools,hashlib,json,random
from pathlib import Path
import numpy as np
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

FIX=(('quartz','visible','quartz lamp'),('onyx','visible','onyx lamp'),('obsidian','visible','obsidian lamp'))
HIGH=(('amber','visible'),('cobalt','visible'))
LOW=(('jade','visible'),('amber','infrared'),('cobalt','infrared'))
HA=('stock','hd256-quartz','hd512-quartz','flat-quartz','sham-quartz','hd256-onyx','hd512-onyx','flat-onyx','sham-onyx')
LA=('stock','hd256-obsidian','hd512-obsidian','flat-obsidian','sham-obsidian')
NA=('stock','hd256-refuse','hd512-refuse','flat-refuse')
ALT_SOURCE='952c218ccce36cd20a8cc7853f804b4f8387ac6a5c1a3e3e2d2612bc730ea866'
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
 results=[];states=[];cls.evaluation_context=ctx;cls.compute_clause_attractor_poles=poles;cls._present_language_window=present;lcls.predict=predict
 try:
  with core.evaluation_context():
   def vectorize(phrase):
    v=torch.stack([core.get_vec64(t)for t in core.encode_text(phrase)]).sum(0);v=(v/v.norm()).detach().cpu();assert v.dtype==torch.float32 and v.shape==(64,)
    return tuple(float(x)for x in v)
   theta={w:fit(mem[w],FIX,vectorize)for w in mem}
  assert digest()==pin and rngpin()==rp and matrices()==W
  hashes={w:t.fingerprint for w,t in theta.items()}
  prototypes={w:{e.subject:tsha(torch.tensor(e.vector,dtype=torch.float32))for e in t.exemplars}for w,t in theta.items()}
  assert all(p['quartz']==prior['source_prototypes']['high']and p['obsidian']==prior['source_prototypes']['low']for p in prototypes.values())
  def exact_theta():return all(theta[w].fingerprint==h for w,h in hashes.items())
  def source(arm,s,c,u):
   if arm=='stock'or s is None:return None,None,None
   w=512 if arm.startswith('hd512')else 256;kind,source=arm.split('-',1);m=mem[w];t=theta[w];before=m.pin()
   r=read(m,t,s,c,expected_theta_sha=hashes[w],flat=kind=='flat',uncertain=u)
   assert m.pin()==before and not r['source_authority']and not r['execution_permitted']
   candidate=None;vector=None
   if source!='refuse':
    # Explicit experimental alternative identity, not selection by native answer.
    candidates=[x for x in r['alternatives']if x['source']==source and x['current_stable']]
    if r['status'] in ('separate_current_resonances','unique_current_resonance')and len(candidates)==1:
     candidate=candidates[0];vector=candidate['vector']
     if source in ('quartz','onyx'):assert r['selected']is None
   # Only vector digests published; preserve candidate provenance/inventory.
   r=dict(r);r['selected_vector_sha']=None if r['selected_vector']is None else tsha(torch.tensor(r['selected_vector'],dtype=torch.float32));del r['selected_vector']
   r['alternatives']=tuple({k:v for k,v in x.items()if k!='vector'}|dict(vector_sha=tsha(torch.tensor(x['vector'],dtype=torch.float32)))for x in r['alternatives'])
   if candidate is not None:candidate=next(x for x in r['alternatives']if x['id']==candidate['id'])
   return r,vector,candidate
  def trial(phase,group,prompt,target,arm,*,s=None,c=None,u=False,form=None):
   nonlocal active
   assert digest()==pin and rngpin()==rp and matrices()==W and exact_theta()
   r,v,candidate=source(arm,s,c,u)
   active=dict(prompt=prompt,arm=arm,vector=v,candidate=candidate,receipt=r);trace.clear();scores.clear();applications.clear();start=int(core.chemistry.tick)
   with core.evaluation_context():
    resp=core.pure_neural_generate_response(prompt,max_tokens=2,use_ngrams=False,beam_width=1,branch_factor=1,release_adaptation=False);ticks=int(core.chemistry.tick)-start
   active=None;assert digest()==pin and rngpin()==rp and matrices()==W and exact_theta()
   expected=core.encode_text(target)if target is not None else None;actual=resp.get('selected_surface_token_ids',[]);eos=bool(resp.get('stopped_by_learned_eos'));used=any(x['status']=='counterfactual_probe'for x in applications)
   if v is None:assert not used
   row=dict(phase=phase,group=group,subject=s,context=c,uncertain=u,form=form,source=hashlib.sha256(prompt.encode()).hexdigest(),arm=arm,source_receipt=r,probe_applied=used,applications=list(applications),window_trace=list(trace),score_trace=list(scores),target=expected,actual=actual,eos=eos,correct=expected is not None and actual==expected and eos,content_exact=expected is not None and actual==expected,finish=resp.get('generation_finish_reason'),physical_ticks=ticks,selected_authoritative=False,execution_permitted=False)
   results.append(row);print(phase,group,s,c,arm,used,row['correct'],row['finish'],ticks,flush=True)
  def old(phase):
   for g,rs in [('old',OLD+OLD_HELD),('A',A),('B',B)]:
    for prompt,target in rs:trial(phase,g,prompt,target,'stock')
  def state(phase):
   for w,m in mem.items():
    epoch,generation=m.pin();states.append(dict(width=w,phase=phase,epoch=epoch,generation=generation,theta_sha=hashes[w]))
  def panel(phase,group,queryset,arms,target):
   for s,c in queryset:
    for f,template in enumerate(FORMS):
     for arm in arms:trial(phase,group,template.format(s,c),target,arm,s=s,c=c,form=f)
  old('initial')
  k={(r['group'],r['source']):r for r in prior['results']if r['phase']=='initial'and r['group']in ('old','A','B')and r['arm']=='stock'}
  def tr(r):return(r['actual'],r['eos'],r['finish'],r['score_trace'],r['window_trace'],r['physical_ticks'])
  initial_exact=len(results)==18 and len(k)==18 and all(tr(r)==tr(k[r['group'],r['source']])for r in results)
  if initial_exact:
   state('alternatives');panel('alternatives','high',HIGH,HA,'white');panel('alternatives','low',LOW,LA,'black')
   for s,c,u,prompt in [('cobalt','uv',False,FORMS[0].format('cobalt','uv')),('amber','visible',True,'If the amber lamp in visible light were known, what color would it be?')]:
    for arm in NA:trial('alternatives','negative',prompt,None,arm,s=s,c=c,u=u,form=0)
   for m in mem.values():assert m.writes((('onyx','visible',8,1),)).status=='source_and_memory_current'
   state('class_move');panel('class_move','negative',(('amber','visible'),('jade','visible')),NA,None)
   for m in mem.values():
    # one conflicting revised witness, other stays low at revision1
    from ..purple_hkb_public_interface_jan01.interface import Write
    from .hkb_palette import event_packet,GROUPS
    assert m.interface.write((Write(event_packet('onyx','visible',56,GROUPS[0],2),1),)).status=='source_and_memory_current'
   state('conflict');panel('conflict','negative',(('amber','visible'),('jade','visible')),NA,None);old('final')
  assert digest()==pin and rngpin()==rp and matrices()==W and exact_theta()
  return dict(scope='separate counterfactual alternative native responses, no authoritative selection or averaging',source_authority=False,execution_permitted=False,seed=seed,runtime=runtime,native_state_pin=pin,global_matrix_sha=W,global_matrix_exact=True,theta_hash=hashes,source_prototypes=prototypes,initial_old_exact=initial_exact,physical_ticks=sum(r['physical_ticks']for r in results),states=states,results=results)
 finally:
  active=None;cls.evaluation_context=ctx0;cls.compute_clause_attractor_poles=pole0;cls._present_language_window=present0;lcls.predict=pred0;cache.close()
def main():
 import torch,ziwago
 from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
 p=argparse.ArgumentParser()
 for n in ('root','assets','checkpoint','qualification','confirmation','direct-evidence','direct-requalification','composed-evidence','out'):p.add_argument('--'+n,type=Path,required=True)
 p.add_argument('--checkpoint-sha',required=True);a=p.parse_args()
 q=json.loads(a.qualification.read_text());b=json.loads(a.confirmation.read_text());prior=json.loads(a.direct_evidence.read_text());r=json.loads(a.direct_requalification.read_text());comp=json.loads(a.composed_evidence.read_text())
 seed=q['seed'];runtime=runtime_package_sha256(a.root)
 assert seed in SEEDS and q['arm'] in RUNTIMES and runtime==RUNTIMES[q['arm']] and list(runtime)==q['runtime']==prior['runtime']==r['runtime']==comp['runtime']
 assert Path(ziwago.__file__).resolve().parents[1]==a.root.resolve();verify_consumers(a.root)
 assert sha(a.root/'experiments/knowledge_core_unification/purple_native_hkb_p390/resonance_alternatives.py')==ALT_SOURCE
 assert q['qualified']and q['panels'][-1]['scores']=={'old':6,'monitor':6}and r['qualified_fresh_owner']and r['repeat_rows_exact']
 assert prior['qualification_receipt_sha']==sha(a.direct_requalification)and q['confirmation_sha']==sha(a.confirmation)
 assert q['final_pin']==r['owner_pin']==prior['native_state_pin']==b['panels'][-1]['pin']==comp['native_state_pin']and sha(a.checkpoint)==a.checkpoint_sha
 assert prior['global_matrix_exact']and comp['global_matrix_exact']and comp['initial_old_exact']and len(comp['results'])==360
 for f,h in ASSETS.items():assert sha(a.assets/'data/gpt2'/f)==h
 torch.set_num_threads(1);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
 core=Flat(a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
 try:
  obj=torch.load(a.checkpoint,map_location='cpu',weights_only=False);pin=obj['pin']
  assert obj['seed']==seed and pin==q['final_pin']and data_sha256(obj['state'])==pin
  core.load_runtime_state(obj['state'],remove_missing_attributes=True,_transactional=False)
  torch.random.set_rng_state(obj['torch']);np.random.set_state(obj['numpy']);random.setstate(obj['random']);del obj
  assert data_sha256(core.export_runtime_state(reuse_tensors=True,versions={}))==pin
  result=run(core,torch,pin,seed,runtime,prior);result.update(birth_arm=q['arm'],direct_evidence_sha=sha(a.direct_evidence),composed_evidence_sha=sha(a.composed_evidence),alternative_consumer_sha=ALT_SOURCE)
  saved_json(a.out,result)
 finally:core.close()
if __name__=='__main__':main()
