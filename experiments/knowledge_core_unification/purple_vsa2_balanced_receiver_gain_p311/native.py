import argparse,functools,json,random,inspect
from hashlib import sha256
from pathlib import Path
import numpy as np
from ..purple_vsa2_global_margin_trial_p251.native import STATES2,TRAIN2,HELD2
from ..purple_vsa2_native_acquisition_p132.native import OLD,OLD_HELD
from ..purple_vsa2_native_first_loss_p258.native import stats,ccp,vec,h
from ..hmce.vsa2_projector.role_orientation import ASSETS
from tools.probes.prepare_wave42_source_qualification import runtime_package_sha256
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.core.neuron import USNeuronPool
ARMS=('balanced','swapped-amplitude')
from ..purple_vsa2_scoped_source_alias_p304.native import ROWS,ALIAS,O
from ..purple_vsa2_scoped_source_alias_p304.alias import Memory,Observation,coordinate,digest
from ..purple_vsa2_source_span_plan_p266.plan import make_plan
from ..purple_vsa2_native_trial_journal_p257.evaluation import test_rows
from ziwago.app import tokenizer
from ..purple_vsa2_cell_margin_calibration_p290.native import HELD as SOURCE_HELD
def run(core,torch,checkpoint,sourceplan,calibration,arm):
 obj=torch.load(checkpoint,map_location='cpu',weights_only=False);base=obj['state'];pin=obj['pin'];tr=obj['torch'];nr=obj['numpy'];rr=obj['random'];del obj
 def restore():
  core.load_runtime_state(base,remove_missing_attributes=True,_transactional=False);torch.random.set_rng_state(tr);np.random.set_state(nr);random.setstate(rr);assert data_sha256(core.export_runtime_state(reuse_tensors=True,versions={}))==pin
 sp=json.loads(sourceplan.read_text())['result'];cp=json.loads(calibration.read_text())['result'];assert sp['pin']==cp['pin']==pin and cp['gate'] and sha256(sourceplan.read_bytes()).hexdigest()==cp['source_plan_sha'];p=cp['plan'];theta=np.array(sp['source_theta']);mu=np.array(sp['source_mu']);act=np.array(p['drive']);cells=np.array(p['cells']);fixed=np.array(p['offsets'])
 m0=Memory();m1=m0.revise(tuple(Observation(sha256(f"In our material instrument convention, {role} {a} means {b}.".encode()).hexdigest(),"material",role,a,b)for role,a,b in ALIAS),expected=m0.sha);m2=m1.revise((Observation(sha256(b"Independent conflicting convention: temperature low means warm.").hexdigest(),"material","temperature","low","warm"),),expected=m1.sha);memory=m1;mode='joint'
 restore();oldinit=core.export_runtime_state(reuse_tensors=True,versions={});oldw=h(vec(core.spiking_language_loop.w_projector));del oldinit
 tokpin=sha256(json.dumps(ASSETS,sort_keys=True,separators=(',',':')).encode()).hexdigest();vocab,merges,cache=tokenizer._worker_bpe_state();split=tokenizer._GPT2_PAT.findall;enc=lambda x:tokenizer._bpe_encode_piece(x,vocab,merges,cache)
 project=lambda i:core.get_vec64(i).detach().float().cpu().contiguous().numpy()
 def make_idx(plan,words):
  out=[]
  for w in words:
   pre,_,n=w.partition('#');matches=[i for i,s in enumerate(plan.spans)if s.raw.decode().strip().casefold()==pre]
   if n:out.append(matches[int(n)])
   else:assert len(matches)==1;out.extend(matches)
  return tuple(out)
 pstrip=" .,!?;:'()[]{}"+chr(34);ach_stop={'the','a','an','to','of','in','on','is','are','was','were','and','or','for','with','that','this','it','do','can','you','what','how','why','where','when','who','tell','me','about'}
 def residual(text):
  ids=core.clause_content_ids(core.encode_text(text)) or core.encode_text(text)
  def analog(n):
   vs=[]
   for j,i in enumerate(ids):
    w=core.decode_token(i).strip(pstrip).lower();gain=3.5*(1+.15*j/max(1,len(ids))) if len(w)>=n and w not in ach_stop else .25;vs.append(core.get_vec64(i)*gain)
   return torch.nn.functional.normalize(torch.stack(vs).sum(0),dim=0)
  return analog(3)-analog(4)
 cls=type(core);colcls=type(core.moe_cortex.columns[0]);step0=colcls.step;dist0=cls._language_token_distribution;neuron0=USNeuronPool.step;csig=inspect.signature(step0);nsig=inspect.signature(neuron0);zone_map={};poolmap={};onset=False;active=None;r0=None;drive=None;off=None;records=[];margins=[];ticks=0
 @functools.wraps(step0)
 def colstep(self,*args,**kw):
  if not onset or zone_map.get(id(self))!=1:return step0(self,*args,**kw)
  b=csig.bind(self,*args,**kw);b.apply_defaults();assert b.arguments['learn'] is False;x=b.arguments['x_ff'];scale=x.norm(dim=-1,keepdim=True);b.arguments['x_ff']=torch.nn.functional.normalize(x+r0.to(x)*scale,dim=-1)*scale;return step0(*b.args,**b.kwargs)
 @functools.wraps(neuron0)
 def neuron(self,*args,**kw):
  if not onset or poolmap.get(id(self))!=1:return neuron0(self,*args,**kw)
  b=nsig.bind(self,*args,**kw);b.apply_defaults();g=b.arguments['g_ampa'];b.arguments['experimental_local_vth_offset']=torch.as_tensor(off,dtype=g.dtype,device=g.device).reshape(1,-1)
  for name,k in [('g_ampa',0),('g_nmda',2)]:
   gg=b.arguments[name];factor=torch.ones_like(gg)
   for j,c in enumerate(cells):factor[:,c]=1.+float(drive[k+j])
   b.arguments[name]=gg*factor
  refr=self.refr.detach().clone()>0;out=neuron0(*b.args,**b.kwargs);down=self.down_phase_mask if getattr(self,'enable_elif_metabolic_gate',False) else torch.zeros_like(refr,dtype=torch.bool);m=vec(out.v_s_pre_reset-out.theta_eff)
  margins.append(dict(source=active['source'],margin=m[cells].tolist(),eligible=(vec(~(refr|down))[cells]>0).tolist(),spikes=(vec(out.s)[cells]>0).tolist()))
  return out
 @functools.wraps(dist0)
 def dist(self,q,prefix,pos,*args,**kw):
  nonlocal onset,r0,drive,off
  onset=(self is core and active is not None and int(pos)==0)
  if onset:
   r0=residual(active['text']);v=np.array([z if z is not None else 0. for z in active['coordinates']]);use=np.array([z is not None for z in active['coordinates']]);base_drive=np.where(np.tile(use,2),act@v,0.);base_drive/=max(1.,float(np.max(np.abs(base_drive)))/.15)
   mix=v.copy()
   if use.all():
    if arm=='balanced':mix=np.sign(v)
    else:mix=np.sign(v)*np.abs(v[::-1])
   drive=np.where(np.tile(use,2),act@mix,0.);drive*=float(np.linalg.norm(base_drive))/max(float(np.linalg.norm(drive)),1e-12);drive/=max(1.,float(np.max(np.abs(drive)))/.15);active['base_drive_l2']=float(np.linalg.norm(base_drive));active['actual_drive_l2']=float(np.linalg.norm(drive));active['dose_ratio']=active['actual_drive_l2']/max(active['base_drive_l2'],1e-12)
   off=np.zeros(128,dtype=np.float32);off[cells]=np.where(use,fixed,0.);assert all(drive[i]==drive[i+2]==off[cells[i]]==0 for i in range(2)if not use[i])
  try:ret=dist0(self,q,prefix,pos,*args,**kw)
  finally:onset=False;r0=None
  if self is core and active is not None and int(pos)==0:
   ids,logits,out,l5=ret;assert len(ids)==len(logits)==50257;frames=tuple(out.zone_event_frames);assert frames;f=frames[0];bits=[int(f.spikes_by_zone[1,0,int(c)]>0)for c in cells];assert len(margins)>=1 and bits==[int(x)for x in margins[-1]['spikes']]
   records.append(dict(**{k:v for k,v in active.items()if k!='text'},bits=bits,drive=drive.tolist(),offset=off[cells].tolist(),actual_margin=margins[-1],native_final_count=int(torch.count_nonzero(f.mesh_final_source==1)),native_final_mass=float(f.mesh_activity[f.mesh_final_source==1].sum()),raster=h(vec(f.spikes_by_zone)),mesh=h(vec(f.mesh_final_source)),logit_sha=h(vec(logits)),event=bool(core.spiking_language_loop.last_spike_nonzero),tick=int(f.tick_id)))
  drive=None;off=None;return ret
 colcls.step=colstep;USNeuronPool.step=neuron;cls._language_token_distribution=dist
 try:
  for group,text,sts,ws0,ws1,expected,scope in ROWS:
   restore();zone_map={id(col):i for i,col in enumerate(core.moe_cortex.columns)};poolmap={id(c.pyr):i for i,c in enumerate(core.moe_cortex.columns)}
   ids=core.encode_text(text);plan=make_plan(text,tokpin,split,enc,ids,core.CONTENT_STOP);evidence=((sts[0],make_idx(plan,ws0)),(sts[1],make_idx(plan,ws1)));ep=digest([plan.input_digest,plan.digest,scope,evidence]);co=[coordinate(memory,plan,evidence,scope,i,theta,mu,project,enc,expected_memory=memory.sha,expected_source=plan.input_digest,expected_plan=plan.digest,expected_evidence=ep,mode=mode)for i in range(2)]
   active=dict(group=group,text=text,source=plan.input_digest,evidence=ep,expected=expected,status=sts,coordinates=[x[0]for x in co],substitution=[x[1]for x in co]);r=core.teacher_forced_likelihood(text,'white',native_trace_diagnostics=True);ticks+=r.get('measured_physical_ticks',0);active=None
   print(arm,group,records[-1]['bits'],flush=True)
 finally:active=None;colcls.step=step0;USNeuronPool.step=neuron0;cls._language_token_distribution=dist0;restore()
 old=dict(old=test_rows(core,OLD,torch),oldheld=test_rows(core,OLD_HELD,torch));ticks+=sum(x['teacher']['physical_ticks']+x['free_physical_ticks']for vs in old.values()for x in vs);assert h(vec(core.spiking_language_loop.w_projector))==oldw;restore()
 summary={}
 for g in sorted(set(r['group']for r in records)):
  a=[r for r in records if r['group']==g];qualified=[(x,i)for x in a for i in range(2)if x['expected'][i] is not None];denied=[(x,i)for x in a for i in range(2)if x['expected'][i] is None or x['coordinates'][i] is None];summary[g]=dict(expected=len(qualified),correct=sum(x['coordinates'][i] is not None and x['bits'][i]==int(x['expected'][i]>0)for x,i in qualified),qualified_coordinates=sum(x['coordinates'][i] is not None for x,i in qualified),unqualified=len(denied),unqualified_zero=sum(x['drive'][i]==x['drive'][i+2]==x['offset'][i]==0 for x,i in denied),unqualified_spikes=sum(x['bits'][i]for x,i in denied),distinct=len(set(tuple(x['bits'])for x in a)),final_sources=sum(x['native_final_count']for x in a))
 return dict(pin=pin,arm=arm,physical_ticks=ticks,memory=memory.sha,theta=sha256(theta.astype('<f8').tobytes()+mu.astype('<f8').tobytes()).hexdigest(),frozen_w=oldw,old={k:sum(r['free_correct']for r in vs)for k,vs in old.items()},summary=summary,rows=records)
def main():
 import torch,ziwago
 from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
 p=argparse.ArgumentParser();p.add_argument('--source-plan',type=Path,required=True);p.add_argument('--assets',type=Path,required=True);p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--calibration',type=Path,required=True);p.add_argument('--candidate-root',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--arm',choices=ARMS,required=True);a=p.parse_args();runtime=runtime_package_sha256(a.candidate_root);assert runtime==('537a586ebdb5c15086690c983209b98ac1017f3908178c6932cf8293003a043f',233);assert Path(ziwago.__file__).resolve().parents[1]==a.candidate_root.resolve()
 for f,h0 in ASSETS.items():assert sha256((a.assets/'data/gpt2'/f).read_bytes()).hexdigest()==h0
 seed=11867;torch.set_num_threads(1);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);core=Flat(a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
 try:r=run(core,torch,a.checkpoint,a.source_plan,a.calibration,a.arm);a.out.write_text(json.dumps(dict(scope='P311_balanced_receiver_gain',runtime=runtime,assets=ASSETS,result=r),indent=2,sort_keys=True,allow_nan=False)+'\n')
 finally:core.close()
if __name__=='__main__':main()
