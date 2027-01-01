"""Second independent broad binary spectral HKB corpus, frozen W and source-only Theta."""
import argparse,functools,hashlib,json,random
from pathlib import Path
from dataclasses import asdict
import numpy as np
from . import spectral_memory as spectral
from .spectral_memory import SpectralMemory,fixtures,fit,read,dataset
from .spectral_birth import SEEDS as TRI_SEEDS,OLD as TRI_OLD,OLD_HELD as TRI_HELD,A as TRI_A,B as TRI_B,fit_gate as tri_gate
from .fit_stop import SEEDS as FIT_SEEDS,fit_gate,stop_at,CHECKS
from .hkb_native import cue,tsha,manifest_verify,ARMS,CONSUMERS
from .exposed_requal import sha,SOURCE
from ..purple_hmt_native_qualification_p367.birth import ASSETS,OLD,OLD_HELD,A,B,saved_json
from ..purple_vsa2_native_trial_journal_p257.evaluation import test_rows
from tools.probes.prepare_wave42_source_qualification import runtime_package_sha256
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.organism.flat import ExternalEvaluationBackupCache
TARGET_SEED=39131
TARGET_IDENTITIES=('orveth','praxil','rathen','sorvek','turvan','ulnex','varith','westron','xavren','yornel','zevrin','nethor')
TARGET_CONTEXTS=('collimated','ambient','transmitted')
def configure():
 spectral.TARGETS=TARGET_IDENTITIES;spectral.CONTEXTS=TARGET_CONTEXTS
configure()
LABELS={0:'black',1:'blue',2:'white'} # scoring only; never read by source calibration/cue
FORMS=('For the lamp logged as {}, report the hue measured with {} illumination.','Under {} lighting, which colour belongs to the catalog entry {}?')
TRI_PANELS=(('old',TRI_OLD+TRI_HELD),('A',TRI_A),('B',TRI_B))
BIN_PANELS=(('old',OLD+OLD_HELD),('A',A),('B',B))

def run(core,torch,owner_pin,seed,runtime,prior,classes,phase_checkpoint):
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
  applications.append(dict(status='applied',profile=active['receipt']['profile'],target_proof=active['receipt']['target']['proof'],source_request_sha=active['receipt']['target']['request_sha'],theta_sha=active['receipt']['theta_sha'],native_input=stats,source_authority=False,execution_permitted=False))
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
 mem={w:SpectralMemory.initial(w,classes)for w in (256,512)};frozen=SpectralMemory.initial(256,classes);results=[];changes=[];states=[]
 cls.evaluation_context=ctx;cls.compute_clause_attractor_poles=poles;cls._present_language_window=present;lcls.predict=predict
 try:
  with core.evaluation_context():
   def vectorize(phrase):
    v=torch.stack([core.get_vec64(t)for t in core.encode_text(phrase)]).sum(0);v=(v/v.norm()).detach().cpu()
    assert v.dtype==torch.float32 and v.shape==(64,)
    return tuple(float(x)for x in v)
   theta={w:fit(mem[w],fixtures(classes),vectorize)for w in mem};frozen_theta=fit(frozen,fixtures(classes),vectorize)
  assert digest()==pin and rngpin()==rp and matrices()==W
  theta_hash={w:t.fingerprint for w,t in theta.items()};fh=frozen_theta.fingerprint
  proto_hash={w:{e.source:tsha(torch.tensor(e.vector,dtype=torch.float32))for e in t.exemplars}for w,t in theta.items()}
  assert proto_hash[256]==proto_hash[512] and len(set(proto_hash[256].values()))==classes
  def frozen_theta_exact():return all(theta[w].fingerprint==h for w,h in theta_hash.items())and frozen_theta.fingerprint==fh
  def memory_receipt(phase):
   for w,m in mem.items():
    epoch,generation=m.pin();p=m.interface.gate.issued.memory.blocks
    states.append(dict(width=w,phase=phase,epoch=epoch,generation=generation,theta_sha=theta_hash[w],signal_bytes=sum(len(x.signal)for x in p),page_signal_sha=[hashlib.sha256(x.signal).hexdigest()for x in p]))
  def evidence(arm,subject,context,hops,uncertain):
   if arm=='stock' or subject is None:return None,None
   w=512 if arm=='hd512' else 256;mm=frozen if arm=='frozen' else mem[w];tt=frozen_theta if arm=='frozen' else theta[w];h=fh if arm=='frozen' else theta_hash[w];before=mm.pin()
   r=read(mm,tt,h,subject,context,flat=arm=='flat',uncertain=uncertain);assert mm.pin()==before and not r['source_authority'] and not r['execution_permitted']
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
   row=dict(phase=phase,group=group,subject=subject,context=context,uncertain=uncertain,form=form,source=hashlib.sha256(prompt.encode()).hexdigest(),arm=arm,source_receipt=receipt,cue_applied=used,applications=list(applications),window_trace=list(trace),score_trace=list(scores),target=expected,actual=actual,eos=eos,correct=expected is not None and actual==expected and eos,content_exact=expected is not None and actual==expected,finish=resp.get('generation_finish_reason'),physical_ticks=ticks)
   results.append(row);print(phase,group,subject,context,hops,arm,used,row['content_exact'],eos,row['finish'],ticks,flush=True)
  source_panels=TRI_PANELS if classes==3 else BIN_PANELS
  d=dataset(TARGET_SEED,classes);cases=sorted(d['values'])
  def old_panel(phase):
   for g,rs in source_panels:
    for prompt,target in rs:trial(phase,g,prompt,target,'stock')
  def compare_initial_old():
   keys={(g,r['source']):r for g,rs in prior.items()for r in rs}
   assert len(keys)==9*classes
   return len(results)==len(keys)and all((r['actual'],r['eos'],r['finish'],r['physical_ticks'])==(keys[(r['group'],r['source'])]['free_ids'],keys[(r['group'],r['source'])]['free_eos'],keys[(r['group'],r['source'])]['finish'],keys[(r['group'],r['source'])]['free_physical_ticks'])for r in results)
  def prompt(s,c,f):return FORMS[f].format(s,c)if f==0 else FORMS[f].format(c,s)
  def positive_panel(phase,addresses,values,negative=()):
   for s,c in addresses:
    label=None if (s,c)in negative else LABELS[values[s,c]]
    for f in (0,1):
     for arm in ARMS:trial(phase,'new',prompt(s,c,f),label,arm,subject=s,context=c,form=f)
  def negative_panel():
   fields=(('unseen-nonce',TARGET_CONTEXTS[0],0,False),(TARGET_IDENTITIES[0],'unknown-spectrum',1,False),(TARGET_IDENTITIES[0],TARGET_CONTEXTS[1],0,True),(TARGET_IDENTITIES[1],TARGET_CONTEXTS[0],1,True))
   for s,c,f,u in fields:
    q=('If the lamp {} in {} illumination were known, what would its recorded hue be?'.format(s,c)if u else prompt(s,c,f))
    for arm in ARMS:trial('final','negative',q,None,arm,subject=s,context=c,form=f,uncertain=u)
  def multiclauses():
   for s,c in cases[:4]:
    q=f'Catalog item: {s}; {c} lighting; report hue. Also keep the identification label distinct.'
    for arm in ARMS:trial('acquire','multiclause',q,LABELS[d['values'][s,c]],arm,subject=s,context=c,form=2)
  def change(w,phase,receipt):
   assert receipt.status=='source_and_memory_current' and not receipt.execution_permitted
   changes.append(dict(width=w,phase=phase,receipt=asdict(receipt)))
  def checkpoint(phase):
   if phase_checkpoint is not None:saved_json(phase_checkpoint.with_suffix('.'+phase+'.json'),dict(scope='sealed phase only; no claim complete',seed=seed,classes=classes,phase=phase,target_dataset_seed=TARGET_SEED,target_identities=TARGET_IDENTITIES,target_contexts=TARGET_CONTEXTS,physical_ticks=sum(r['physical_ticks']for r in results),changes=changes,memory_states=states,results=results))
  memory_receipt('initial');old_panel('initial');initial_exact=compare_initial_old()
  if initial_exact:
   positive_panel('initial',cases[:6],d['values']);checkpoint('initial')
   for w,m in mem.items():
    for i in range(0,len(d['acquire']),16):change(w,'acquire',m.writes(d['acquire'][i:i+16]))
   memory_receipt('acquire');positive_panel('acquire',cases,d['values']);multiclauses();old_panel('acquire');checkpoint('acquire')
   changed=[(s,c)for s,c,i,r in d['revise']]+list(d['revoked'])+list(d['conflicts']);assert len(set(changed))==8
   for w,m in mem.items():
    change(w,'revise',m.writes(d['revise']))
    for s,c in d['revoked']:change(w,'revoke',m.revoke(s,c))
    for s,c,i,r in d['conflict_ops']:change(w,'conflict',m.conflict(s,c,i,r))
   memory_receipt('final');positive_panel('final',changed+[a for a in cases if a not in changed][:4],d['revised'],d['revoked']+d['conflicts'])
   negative_panel();old_panel('final');checkpoint('final')
  assert digest()==pin and rngpin()==rp and matrices()==W and frozen_theta_exact()
  return dict(scope='actual native scoped spectral source-conditioned cue, no act permission or autonomous parser',classes=classes,target_dataset_seed=TARGET_SEED,target_identities=TARGET_IDENTITIES,target_contexts=TARGET_CONTEXTS,source_authority=False,execution_permitted=False,seed=seed,runtime=runtime,native_state_pin=pin,global_matrix_sha=W,global_matrix_exact=True,theta_hash=theta_hash,source_prototypes=proto_hash,initial_old_exact=initial_exact,physical_ticks=sum(r['physical_ticks']for r in results),changes=changes,memory_states=states,results=results)
 finally:
  active=None;cls.evaluation_context=ctx0;cls.compute_clause_attractor_poles=pole0;cls._present_language_window=present0;lcls.predict=pred0;cache.close()

def main():
 import torch,ziwago
 from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
 p=argparse.ArgumentParser()
 for n in ('root','assets','checkpoint','manifest','qualification','confirmation','out'):p.add_argument('--'+n,type=Path,required=True)
 p.add_argument('--classes',type=int,choices=(2,),required=True);p.add_argument('--prior-complete',type=Path,required=True);a=p.parse_args()
 completed=json.loads(a.prior_complete.read_text());assert len(completed['results'])==750 and completed['qualification'] and completed['classes']==2 and completed['seed']==12643
 q=json.loads(a.qualification.read_text());m=json.loads(a.manifest.read_text());b=json.loads(a.confirmation.read_text())
 seed=q['seed'];runtime=runtime_package_sha256(a.root);classes=a.classes
 research_files={k:sha(Path(__file__).with_name(k))for k in ('spectral_repeat_native.py','spectral_birth.py','spectral_memory.py','source_calibration.py','hkb_native.py','fit_stop.py')}
 research_sha=hashlib.sha256(json.dumps(research_files,sort_keys=True,separators=(',',':')).encode()).hexdigest()
 assert runtime==SOURCE and Path(ziwago.__file__).resolve().parents[1]==a.root.resolve();manifest_verify(a.root)
 assert seed==m['seed']==b['seed'] and list(runtime)==q['runtime']==m['runtime']and q['qualified']and m['qualified']
 assert q['scores']=={'old':3*classes,'monitor':3*classes}and q['arm']==m['arm']=='fit-stop'and b['wave']==q['stop_wave']
 assert q['final_pin']==m['owner_pin']==b['pin']and sha(a.qualification)==m['outcome_sha']and sha(a.confirmation)==q['confirmation_sha']==m['confirmation_sha']and sha(a.checkpoint)==m['snapshot_sha']and a.checkpoint.stat().st_size==m['snapshot_bytes']
 if classes==3:
  assert seed in TRI_SEEDS and q['classes']==3 and sha(Path(__file__).with_name('spectral_birth.py'))==m['script_sha'];gate=tri_gate;panels=TRI_PANELS
 else:
  assert seed==12647 and sha(Path(__file__).with_name('fit_stop.py'))==m['script_sha'];gate=fit_gate;panels=BIN_PANELS
 n=q['stop_wave'];assert [c['wave']for c in q['fit_checks']]==[i for i in CHECKS if i<=n]and all(c['fit_gate']==gate(c['rows'])for c in q['fit_checks'])and n==stop_at([(c['wave'],c['fit_gate'])for c in q['fit_checks']])
 for f,h in ASSETS.items():assert sha(a.assets/'data/gpt2'/f)==h
 torch.set_num_threads(1);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
 core=Flat(a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
 try:
  obj=torch.load(a.checkpoint,map_location='cpu',weights_only=False);pin=obj['pin']
  assert obj['seed']==seed and pin==q['final_pin']and data_sha256(obj['state'])==pin
  core.load_runtime_state(obj['state'],remove_missing_attributes=True,_transactional=False)
  torch.random.set_rng_state(obj['torch']);np.random.set_state(obj['numpy']);random.setstate(obj['random']);del obj
  assert data_sha256(core.export_runtime_state(reuse_tensors=True,versions={}))==pin
  origin={'old':q['groups']['old'],'A':q['groups']['monitor'],'B':b['rows']};repeated={g:test_rows(core,rs,torch)for g,rs in panels}
  ticks=sum(r['teacher']['physical_ticks']+r['free_physical_ticks']for rs in repeated.values()for r in rs)
  exact=origin==repeated
  saved_json(a.out.with_suffix('.requalification.json'),dict(scope='read-only exact qualified source recheck before broad spectral HKB',seed=seed,classes=classes,runtime=runtime,owner_pin=pin,repeat_rows_exact=exact,qualification_ticks=ticks,groups=repeated))
  if not exact:
   saved_json(a.out,dict(scope='refused spectral native transfer on exact requalification mismatch',classes=classes,seed=seed,physical_ticks=0,qualification=False));return
  result=run(core,torch,pin,seed,runtime,origin,classes,a.out);result.update(qualification=True,first_broad_complete_sha=sha(a.prior_complete),qualification_sha=sha(a.out.with_suffix('.requalification.json')),hkb_consumers=CONSUMERS,research_source_sha=research_sha,research_source_files=research_files)
  saved_json(a.out,result)
 finally:core.close()
if __name__=='__main__':main()
