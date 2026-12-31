import argparse,functools,inspect,json,random
from hashlib import sha256
from pathlib import Path
import numpy as np
from ..purple_vsa2_global_margin_trial_p251.native import STATES2,TRAIN2,HELD2
from ..purple_vsa2_native_acquisition_p132.native import OLD,OLD_HELD
from ..purple_vsa2_native_trial_journal_p257.evaluation import test_rows
from ..purple_vsa2_native_wave_resume_p278.journal import WaveJournal
from ..hmce.vsa2_projector.role_orientation import ASSETS
from tools.probes.prepare_wave42_source_qualification import runtime_package_sha256
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.core.neuron import USNeuronPool
from ziwago.app.data import TokenizedDialogPair
ARMS=('projected','normmatch')
def run(core,torch,checkpoint,sourceplan,calibration,arm,journal_path,runtime,basis_file,basis_report,probe=False):
 obj=torch.load(checkpoint,map_location='cpu',weights_only=False);basepin=obj['pin'];core.load_runtime_state(obj['state'],remove_missing_attributes=True,_transactional=False);torch.random.set_rng_state(obj['torch']);np.random.set_state(obj['numpy']);random.setstate(obj['random']);assert data_sha256(core.export_runtime_state(reuse_tensors=True,versions={}))==basepin;del obj
 loop=core.spiking_language_loop;loop.projector_optimizer='sgd';loop.representation_updates_enabled=False;loop.mesh_synapse_updates_enabled=False;core.online_learning_enabled=False;core.external_online_learning_allowed=False
 train=[(t.format(a,b),label)for a,b,label in STATES2 for t in TRAIN2];held=[(HELD2[0].format(a,b),label)for a,b,label in STATES2]+[(HELD2[1].format(b,a),label)for a,b,label in STATES2]
 # Independently supplied known source-form membership, never response label.
 known={tuple(core.encode_text(p)):p for p,t in train+held};assert len(known)==16
 sp=json.loads(sourceplan.read_text())['result'];cp=json.loads(calibration.read_text())['result'];assert sp['pin']==cp['pin']==basepin and cp['gate'] and sha256(sourceplan.read_bytes()).hexdigest()==cp['source_plan_sha']
 br=json.loads(basis_report.read_text())['result'];assert br['pin']==basepin and br['basis_file_sha']==sha256(basis_file.read_bytes()).hexdigest() and br['oldcal_qualified']>=2 and br['geometry']['expanded_old_null']['norms']['newheld:0']['mean']>=.15
 with np.load(basis_file,allow_pickle=False)as v:
  assert str(v['owner_pin'])==basepin and str(v['source_plan_sha'])==sha256(sourceplan.read_bytes()).hexdigest() and str(v['receiver_calibration_sha'])==sha256(calibration.read_bytes()).hexdigest()
  basis0=torch.as_tensor(v['expanded'].copy(),dtype=torch.float64);X=torch.as_tensor(v['expanded_features'].copy(),dtype=torch.float32)
 assert basis0.shape[1]==loop.w_projector.shape[0] and X.shape[1]==loop.w_projector.shape[0];assert torch.allclose(basis0@basis0.T,torch.eye(len(basis0),dtype=torch.float64),atol=1e-8,rtol=0)
 raw0=(X@loop.w_projector.detach()).clone();credit_log=[]
 import ziwago.cortex.spiking_language as sl
 upd0=sl._update_projector
 def project_credit(weights,features,error,gain,**kw):
  assert kw.get('optimizer')=='sgd' and kw.get('weight_decay',0.)==0.
  x=features.detach().double();p=x-basis0.T@(basis0@x);ratio=float(p.norm()/max(float(x.norm()),1e-12));ratio=min(1.,max(0.,ratio));proj=p.to(features)
  dot=float((X.double()@p).abs().max());assert dot<=1e-7*max(1.,float(x.norm())*float(X.norm()))
  if arm=='projected':raw,applied=upd0(weights,proj,error,gain,**kw)
  else:raw,applied=upd0(weights,features,error,gain*ratio,**kw)
  credit_log.append(dict(wave=waveid,source=None if active is None else sha256(active.encode()).hexdigest(),ratio=ratio,protected_dot=dot,raw=raw,applied=applied))
  return raw,applied
 p=cp['plan'];theta=np.array(sp['source_theta']);mu=np.array(sp['source_mu']);act=np.array(p['drive']);cells=np.array(p['cells']);offset=np.zeros(128,dtype=np.float32);offset[cells]=np.array(p['offsets'])
 def arr(x):return x.detach().float().cpu().contiguous().numpy().reshape(-1).copy()
 def h(x):return sha256(arr(x).astype('<f4').tobytes()).hexdigest()
 pstrip=" .,!?;:'()[]{}"+chr(34);ach_stop={"the","a","an","to","of","in","on","is","are","was","were","and","or","for","with","that","this","it","do","can","you","what","how","why","where","when","who","tell","me","about"}
 def residual(text):
  ids=core.clause_content_ids(core.encode_text(text)) or core.encode_text(text)
  def analog(n):
   vs=[]
   for j,i in enumerate(ids):
    w=core.decode_token(i).strip(pstrip).lower();gain=3.5*(1+.15*j/max(1,len(ids))) if len(w)>=n and w not in ach_stop else .25;vs.append(core.get_vec64(i)*gain)
   return torch.nn.functional.normalize(torch.stack(vs).sum(0),dim=0)
  return analog(3)-analog(4)
 def coordinate(text):
  v=arr(torch.nn.functional.normalize(torch.stack([core.get_vec64(i)for i in core.encode_text(text)]).sum(0),dim=0));return np.clip((v-mu)@theta,-1.,1.)
 def dg():return data_sha256(core.export_runtime_state(reuse_tensors=True,versions={}))
 cls=type(core);prep0=cls._prepare_language_query;comp0=cls._language_token_components;colcls=type(core.moe_cortex.columns[0]);col0=colcls.step;ns0=USNeuronPool.step;csig=inspect.signature(col0);nsig=inspect.signature(ns0);active=None;onset=False;r0=None;drive=None;zone_map={};poolmap={};records=[];evaluation_audits=[];phase='initial';waveid=0
 @functools.wraps(prep0)
 def prep(self,prompt,*args,**kw):
  nonlocal active,zone_map,poolmap
  if self is core:
   active=known.get(tuple(self.encode_text(prompt)));zone_map={id(col):i for i,col in enumerate(core.moe_cortex.columns)};poolmap={id(c.pyr):i for i,c in enumerate(core.moe_cortex.columns)}
  return prep0(self,prompt,*args,**kw)
 @functools.wraps(col0)
 def col(self,*args,**kw):
  if not onset or zone_map.get(id(self))!=1:return col0(self,*args,**kw)
  b=csig.bind(self,*args,**kw);b.apply_defaults();x=b.arguments['x_ff'];scale=x.norm(dim=-1,keepdim=True);b.arguments['x_ff']=torch.nn.functional.normalize(x+r0.to(x)*scale,dim=-1)*scale;return col0(*b.args,**b.kwargs)
 @functools.wraps(ns0)
 def neuron(self,*args,**kw):
  if not onset or poolmap.get(id(self))!=1:return ns0(self,*args,**kw)
  b=nsig.bind(self,*args,**kw);b.apply_defaults();g=b.arguments['g_ampa'];b.arguments['experimental_local_vth_offset']=torch.as_tensor(offset,dtype=g.dtype,device=g.device).reshape(1,-1)
  for name,k in [('g_ampa',0),('g_nmda',2)]:
   gg=b.arguments[name];factor=torch.ones_like(gg)
   for j,c in enumerate(cells):factor[:,c]=1.+float(drive[k+j])
   b.arguments[name]=gg*factor
  return ns0(*b.args,**b.kwargs)
 @functools.wraps(comp0)
 def comp(self,q,prefix,pos,*args,**kw):
  nonlocal onset,r0,drive
  if self is not core or active is None or int(pos)!=0:return comp0(self,q,prefix,pos,*args,**kw)
  text=active;onset=True;r0=residual(text);z=coordinate(text);mix=z
  drive=act@mix;drive=drive/max(1.,float(np.max(np.abs(drive)))/.15)
  try:
   ret=comp0(self,q,prefix,pos,*args,**kw);out=ret[1];frames=tuple(out.zone_event_frames);assert len(frames)>=1;f=frames[0]
   records.append(dict(phase=phase,wave=waveid,source=sha256(text.encode()).hexdigest(),coordinate=z.tolist(),drive=drive.tolist(),actual_spikes=torch.nonzero(f.spikes_by_zone[1,0]>0).flatten().tolist(),zone1_final=int(torch.count_nonzero(f.mesh_final_source==1)),zone1_mass=float(f.mesh_activity[f.mesh_final_source==1].sum()),raster=h(f.spikes_by_zone),mesh=h(f.mesh_final_source),event=bool(loop.last_spike_nonzero),tick=int(f.tick_id),q=h(q),actual_frames=len(frames)))
   return ret
  finally:onset=False;r0=None;drive=None
 cls._prepare_language_query=prep;cls._language_token_components=comp;colcls.step=col;USNeuronPool.step=neuron;sl._update_projector=project_credit
 def evaluate(rows):
  # P257 cached evaluator rejected exact state before first new read (precondition).
  # Use an independently verified full local snapshot per evaluation cohort,
  # explicitly restore between every teacher/free read; no evaluation write
  # survives. Record any transient state difference instead of bypassing guard.
  from ziwago.app import tokenizer
  # Evaluation-only reference BPE uses a private scratch cache, not the
  # process-local native cache included in the live checkpoint digest.
  before_pin=dg();vocab,merges,_=tokenizer._worker_bpe_state();scratch={}
  expected_ids=[[i for piece in tokenizer._GPT2_PAT.findall(" "+target.strip()) for i in tokenizer._bpe_encode_piece(piece,vocab,merges,scratch)]if target.strip()else [] for _,target in rows];assert dg()==before_pin;snapshot=core.export_runtime_state();pin0=dg();pin_saved=data_sha256(snapshot);assert pin_saved==pin0==before_pin,(pin_saved,pin0,before_pin)
  tr0=torch.random.get_rng_state();nr0=np.random.get_state();rr0=random.getstate()
  def rngpin():
   n=np.random.get_state();return sha256(torch.random.get_rng_state().numpy().tobytes()+n[1].tobytes()+repr((n[0],n[2:],random.getstate())).encode()).hexdigest()
  rp=rngpin()
  def restore_eval():
   core.load_runtime_state(snapshot,remove_missing_attributes=True,_transactional=False);torch.random.set_rng_state(tr0);np.random.set_state(nr0);random.setstate(rr0);assert dg()==pin0 and rngpin()==rp
  def audit(which,source):
   current=core.export_runtime_state(reuse_tensors=True,versions={});d=data_sha256(current);rn=rngpin();changed=[]
   if d!=pin0:
    changed=[k for k in sorted(set(snapshot)|set(current))if k not in snapshot or k not in current or data_sha256(snapshot[k])!=data_sha256(current[k])]
   evaluation_audits.append(dict(wave=waveid,phase=phase,source=source,mode=which,transient_state_equal=d==pin0,transient_rng_equal=rn==rp,changed_keys=changed,restore_required=(d!=pin0 or rn!=rp)))
   del current
   if d!=pin0 or rn!=rp:restore_eval()
  out=[]
  for (prompt,target),exp in zip(rows,expected_ids):
   source=sha256(prompt.encode()).hexdigest();teacher=core.teacher_forced_likelihood(prompt,target,native_trace_diagnostics=True)
   if teacher.get('available'):
    t=teacher['token_rank_trace'][0];term=teacher.get('termination',{});teach=dict(event=t['mesh_event_available'],target_rank=t['target_rank_in_evaluated_distribution'],candidate_count=t['candidate_count'],top1=t['correct_top1'],eos=term.get('correct'),physical_ticks=teacher.get('measured_physical_ticks',0))
   else:teach=dict(available=False,reason=teacher.get('reason'),physical_ticks=0)
   audit('teacher',source);start=int(core.chemistry.tick)
   with core.evaluation_context():resp=core.pure_neural_generate_response(prompt,max_tokens=2,use_ngrams=False,beam_width=1,branch_factor=1,release_adaptation=False);nt=int(core.chemistry.tick)-start
   audit('free',source);actual=resp.get('selected_surface_token_ids',[]);eos=bool(resp.get('stopped_by_learned_eos'));out.append(dict(source=source,target=exp,teacher=teach,free_ids=actual,free_eos=eos,free_correct=actual==exp and eos,finish=resp.get('generation_finish_reason'),free_physical_ticks=nt))
  assert dg()==pin0 and rngpin()==rp;return out
 def ev_ticks(g):return sum(r['teacher']['physical_ticks']+r['free_physical_ticks']for vs in g.values()for r in vs)
 def scores(g):return {k:sum(r['free_correct']for r in vs)for k,vs in g.items()}
 identity=dict(base=basepin,runtime=list(runtime),arm=arm,source=sha256(sourceplan.read_bytes()).hexdigest(),cal=sha256(calibration.read_bytes()).hexdigest(),script=sha256(Path(__file__).read_bytes()).hexdigest(),basis=br['basis_file_sha'])
 j=WaveJournal(journal_path,identity) if not probe else None
 try:
  resume=j.load(torch) if j else None
  if resume:
   completed,payload=resume;core.load_runtime_state(payload['state'],remove_missing_attributes=True,_transactional=False);torch.random.set_rng_state(payload['torch']);np.random.set_state(payload['numpy']);random.setstate(payload['random']);assert dg()==payload['pin'];waves=payload['waves'];evaluations=payload['evaluations'];records=payload['records'];evaluation_audits=payload['evaluation_audits'];credit_log=payload['credit_log'];baseline=payload['baseline'];del payload;print('verified resumed wave',completed,flush=True)
  else:
   completed=0;waves=[];evaluations=[];baseline=dict(old=evaluate(OLD),oldheld=evaluate(OLD_HELD));assert scores(baseline)['old']==4 and scores(baseline)['oldheld']==2;print(arm,'initial',scores(baseline),len(records),flush=True)
  if probe:return dict(arm=arm,initial=scores(baseline),records=records,physical_ticks=ev_ticks(baseline))
  for i in range(completed+1,5):
   waveid=i;phase='train';pairs=[TokenizedDialogPair('p305-'+str(n),core.encode_text(q),core.encode_text(t),quality_reward_hint=2.)for n,(q,t)in enumerate(train)];start=int(core.chemistry.tick);before=len(records);r=core.train_wave_with_neuromodulator_reward(pairs,wave_idx=16+i,training_modules='spiking,hippocampus');ticks=int(core.chemistry.tick)-start;assert len(records)-before==8 and len(loop.token_ids)==50257
   delta=X@loop.w_projector.detach()-raw0;waves.append(dict(wave=i,ticks=ticks,updates=r.get('spiking_token_updates'),eventless=r.get('spiking_eventless_tokens'),protected_fit_logit_drift=float(delta.abs().max()),protected_fit_rms=float(delta.square().mean().sqrt())));print(arm,waves[-1],flush=True)
   if i==4:
    phase='eval';g=dict(old=evaluate(OLD),oldheld=evaluate(OLD_HELD),new=evaluate(train),held=evaluate(held));evaluations.append(dict(wave=i,groups=g,scores=scores(g)));print(arm,i,evaluations[-1]['scores'],flush=True)
   payload=dict(state=core.export_runtime_state(),pin=dg(),torch=torch.random.get_rng_state(),numpy=np.random.get_state(),random=random.getstate(),waves=waves,evaluations=evaluations,records=records,evaluation_audits=evaluation_audits,credit_log=credit_log,baseline=baseline);j.save(i,payload,torch);del payload
  final=evaluations[-1]['scores'];gate=final['old']==4 and final['oldheld']==2 and final['new']>=6 and final['held']>=6
  return dict(arm=arm,base=basepin,baseline=baseline,waves=waves,evaluations=evaluations,records=records,evaluation_audits=evaluation_audits,credit_log=credit_log,basis_sha=br["basis_file_sha"],gate=gate,physical_ticks=sum(w['ticks']for w in waves)+ev_ticks(baseline)+sum(ev_ticks(e['groups'])for e in evaluations),final_pin=dg())
 finally:cls._prepare_language_query=prep0;cls._language_token_components=comp0;colcls.step=col0;USNeuronPool.step=ns0;sl._update_projector=upd0
def main():
 import torch,ziwago
 from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
 p=argparse.ArgumentParser();p.add_argument('--basis-file',type=Path,required=True);p.add_argument('--basis-report',type=Path,required=True);p.add_argument('--assets',type=Path,required=True);p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--source-plan',type=Path,required=True);p.add_argument('--calibration',type=Path,required=True);p.add_argument('--candidate-root',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--arm',choices=ARMS,required=True);p.add_argument('--probe',action='store_true');a=p.parse_args();runtime=runtime_package_sha256(a.candidate_root);assert runtime==('537a586ebdb5c15086690c983209b98ac1017f3908178c6932cf8293003a043f',233);assert Path(ziwago.__file__).resolve().parents[1]==a.candidate_root.resolve()
 for f,h in ASSETS.items():assert sha256((a.assets/'data/gpt2'/f).read_bytes()).hexdigest()==h
 seed=11867;torch.set_num_threads(1);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);core=Flat(a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
 try:r=run(core,torch,a.checkpoint,a.source_plan,a.calibration,a.arm,a.out.with_suffix('.journal.json'),runtime,a.basis_file,a.basis_report,a.probe);a.out.write_text(json.dumps(dict(scope='P313_receptor_orthogonal_credit',runtime=runtime,assets=ASSETS,result=r),indent=2,sort_keys=True,allow_nan=False)+'\n')
 finally:core.close()
if __name__=='__main__':main()
