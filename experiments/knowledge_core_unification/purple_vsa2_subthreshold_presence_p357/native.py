"""Experimental native online role-allocated physical microbank. No base W writes."""
import argparse,copy,functools,inspect,json,random
from hashlib import sha256
from pathlib import Path
import numpy as np
from ..purple_vsa2_prospective_owner_p348.birth import OLD,OLD_HELD,A as OLD_MONITOR,B as OLD_CONFIRM,ASSETS
from ..purple_vsa2_native_wave_resume_p278.journal import WaveJournal
from tools.probes.prepare_wave42_source_qualification import runtime_package_sha256
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.core.neuron import USNeuronPool
from ziwago.app.data import TokenizedDialogPair
ARMS=('global_three_spike','global_two_analog','global_two_swap','global_two_zero')
STATES2=(('cold','dry','red'),('cold','wet','blue'),('warm','dry','green'),('warm','wet','yellow'))
TRAIN2=('The material is {} and {}. Give its assigned label.','A sample has {} temperature and {} moisture. State its label.')
HELD2=('Which label applies to {} temperature and {} moisture?','Given {} moisture with {} temperature, tell the label.')
FRESH2=('A specimen has {} temperature paired with {} moisture. What label fits?','For this {} and {} material, report the classification.','Assign a code when the temperature is {} while the moisture is {}.')
NEG=(('The material is unknown.',None),('If it is warm and wet, classify it.',None),('This object could be dry or wet, with no confirmed temperature.',None),('Reported temperature is warm, but moisture is not known.',None))
def arr(x):return x.detach().float().cpu().contiguous().numpy().reshape(-1).copy()
def h(v):return sha256(np.asarray(v,dtype='<f4').tobytes()).hexdigest()
def run(core,torch,checkpoint,arm,journal_path,runtime):
 import ziwago.cortex.spiking_language as sl
 obj=torch.load(checkpoint,map_location='cpu',weights_only=False);basepin=obj['pin'];core.load_runtime_state(obj['state'],remove_missing_attributes=True,_transactional=False);torch.random.set_rng_state(obj['torch']);np.random.set_state(obj['numpy']);random.setstate(obj['random']);assert data_sha256(core.export_runtime_state(reuse_tensors=True,versions={}))==basepin;del obj
 loop=core.spiking_language_loop;loop.projector_optimizer='sgd';loop.representation_updates_enabled=False;loop.mesh_synapse_updates_enabled=False;loop.projector_updates_enabled=True;core.online_learning_enabled=False;core.external_online_learning_allowed=False
 w0=data_sha256(loop.w_projector)
 train=[(t.format(a,b),label)for a,b,label in STATES2 for t in TRAIN2]
 held=[(HELD2[0].format(a,b),label)for a,b,label in STATES2]+[(HELD2[1].format(b,a),label)for a,b,label in STATES2]
 fresh=[(t.format(a,b),label)for a,b,label in STATES2 for t in FRESH2]
 neg=list(NEG)
 # Authored source-property observer; no response label enters coordinate fit or projection.
 roles={t.format(a,b):(a,b)for a,b,_ in STATES2 for t in (*TRAIN2,HELD2[0],*FRESH2)}
 roles.update({HELD2[1].format(b,a):(a,b)for a,b,_ in STATES2})
 known={tuple(core.encode_text(p)):p for p in roles};assert len(known)==28
 def source_span(text,word):
  ids=tuple(core.encode_text(text));span=tuple(core.encode_text(" "+word))
  hits=[j for j in range(len(ids)-len(span)+1)if ids[j:j+len(span)]==span]
  if len(hits)!=1:raise ValueError("ambiguous or missing attested source span")
  return span
 def source_vector(text):
  return arr(torch.nn.functional.normalize(torch.stack([core.get_vec64(i)for i in core.encode_text(text)]).sum(0),dim=0)).astype(float)
 def role_vector(text,j):
  return arr(torch.nn.functional.normalize(torch.stack([core.get_vec64(i)for i in source_span(text,roles[text][j])]).sum(0),dim=0)).astype(float)
 Y=2*np.array([[i//2,i%2]for i in range(4)for _ in TRAIN2])-1
 X=np.stack([source_vector(p)for p,_ in train]);mu=X.mean(0);Z=X-mu;theta=np.linalg.solve(Z.T@Z+.01*np.eye(64),Z.T@Y)
 typed_mu=[];typed_theta=[]
 for j in range(2):
  Xj=np.stack([role_vector(p,j)for p,_ in train]);mj=Xj.mean(0);Zj=Xj-mj
  typed_mu.append(mj);typed_theta.append(np.linalg.solve(Zj.T@Zj+.01*np.eye(64),Zj.T@Y[:,j]))
 typed_mu=np.stack(typed_mu);typed_theta=np.stack(typed_theta)
 def coords(text):
  return np.clip(np.array([(role_vector(text,j)-typed_mu[j])@typed_theta[j]for j in range(2)]),-1.,1.)
 srcfit=int(sum(np.sum((coords(p)>0)==(Y[i]>0))for i,(p,_) in enumerate(train)))
 if srcfit!=16:raise ValueError("training role source calibration failed")
 source_theta_receipt=dict(pooled_theta=theta.tolist(),pooled_mu=mu.tolist(),typed_theta=typed_theta.tolist(),typed_mu=typed_mu.tolist(),fit_correct=srcfit,theta_sha=h(typed_theta),mu_sha=h(typed_mu))
 A=torch.zeros((8,50257),dtype=loop.w_projector.dtype,device=loop.w_projector.device);basis=None;rng=np.random.default_rng(331)
 cls=type(core);prep0=cls._prepare_language_query;comp0=cls._language_token_components;colcls=type(core.moe_cortex.columns[0]);col0=colcls.step;ns0=USNeuronPool.step;csig=inspect.signature(col0);nsig=inspect.signature(ns0);upd0=sl._update_projector
 assert loop not in sl._LOCAL_READOUTS
 active=None;onset=False;r0=None;z=None;allocation=[];trace=None;pending=None;current_pos=0;zone_map={};poolmap={};records=[];credit=[];score_log=[];phase='initial';waveid=0;shadow_count=0;evals=[];waves=[]
 pstrip=" .,!?;:'()[]{}"+chr(34);ach_stop={'the','a','an','to','of','in','on','is','are','was','were','and','or','for','with','that','this','it','do','can','you','what','how','why','where','when','who','tell','me','about'}
 def residual(text):
  ids=core.clause_content_ids(core.encode_text(text)) or core.encode_text(text)
  def analog(n):
   vs=[]
   for j,i in enumerate(ids):
    w=core.decode_token(i).strip(pstrip).lower();gain=3.5*(1+.15*j/max(1,len(ids))) if len(w)>=n and w not in ach_stop else .25;vs.append(core.get_vec64(i)*gain)
   return torch.nn.functional.normalize(torch.stack(vs).sum(0),dim=0)
  return analog(3)-analog(4)
 def coordinate(text):
  return coords(text)
 def dg():return data_sha256(core.export_runtime_state(reuse_tensors=True,versions={}))
 @functools.wraps(prep0)
 def prep(self,prompt,*args,**kw):
  nonlocal active,trace,pending,zone_map,poolmap,allocation
  if self is core:
   active=known.get(tuple(self.encode_text(prompt)));trace=None;pending=None;allocation=[];zone_map={id(col):i for i,col in enumerate(core.moe_cortex.columns)};poolmap={id(c.pyr):i for i,c in enumerate(core.moe_cortex.columns)}
  return prep0(self,prompt,*args,**kw)
 @functools.wraps(col0)
 def col(self,*args,**kw):
  if not onset or zone_map.get(id(self))!=1:return col0(self,*args,**kw)
  b=csig.bind(self,*args,**kw);b.apply_defaults();x=b.arguments['x_ff'];scale=x.norm(dim=-1,keepdim=True);b.arguments['x_ff']=torch.nn.functional.normalize(x+r0.to(x)*scale,dim=-1)*scale;return col0(*b.args,**b.kwargs)
 @functools.wraps(ns0)
 def neuron(self,*args,**kw):
  nonlocal shadow_count
  if not onset or poolmap.get(id(self))!=1:return ns0(self,*args,**kw)
  b=nsig.bind(self,*args,**kw);b.apply_defaults();ga=b.arguments['g_ampa'];refr=arr(self.refr)>0;off=np.zeros(128,dtype=np.float32);gain=np.ones(128,dtype=np.float32);chosen=[]
  signature=lambda p:data_sha256({k:v.clone()for k,v in vars(p).items()if isinstance(v,torch.Tensor)})
  owner0=signature(self);rng0=torch.random.get_rng_state();np0=np.random.get_state();rr0=random.getstate();clock=int(core.chemistry.tick)
  shadow=copy.deepcopy(self);bb=nsig.bind(shadow,*args,**kw);bb.apply_defaults()
  for k,v in list(bb.arguments.items()):
   if isinstance(v,torch.Tensor):bb.arguments[k]=v.detach().clone()
   elif isinstance(v,dict):bb.arguments[k]=copy.deepcopy(v)
  bb.arguments['experimental_local_vth_offset']=None
  try:neutral=ns0(*bb.args,**bb.kwargs)
  finally:torch.random.set_rng_state(rng0);np.random.set_state(np0);random.setstate(rr0)
  assert signature(self)==owner0 and int(core.chemistry.tick)==clock and torch.equal(torch.random.get_rng_state(),rng0);shadow_count+=1
  m=arr(neutral.v_s_pre_reset-neutral.theta_eff);down=arr(shadow.down_phase_mask)>0 if getattr(shadow,'enable_elif_metabolic_gate',False)else np.zeros(128,dtype=bool);eligible=~(refr|down)
  n=3 if arm=='global_three_spike'else 2
  drive=z[::-1] if arm=='global_two_swap'else z
  if arm=='global_two_zero':drive=np.zeros(2,dtype=float)
  cells=sorted([int(c)for c in np.flatnonzero(eligible & (abs(m)<=.25))],key=lambda c:(abs(float(m[c])),c))[:n]
  chosen=[[c]for c in cells]+[[]for _ in range(n-len(cells))]
  for i,c in enumerate(cells):off[c]=-float(m[c]);gain[c]=1.+.15*(float(drive[i])if i<2 else 1.)
  off_t=torch.as_tensor(off,dtype=ga.dtype,device=ga.device).reshape(1,-1)
  # Second diagnostic clone: identical bounded threshold offsets but no
  # directional AMPA modulation. This measures actual analog displacement,
  # never counts the clone as a physical tick or fabricates a marker spike.
  calibrated=copy.deepcopy(self);cc=nsig.bind(calibrated,*args,**kw);cc.apply_defaults()
  for k,v in list(cc.arguments.items()):
   if isinstance(v,torch.Tensor):cc.arguments[k]=v.detach().clone()
   elif isinstance(v,dict):cc.arguments[k]=copy.deepcopy(v)
  cc.arguments['experimental_local_vth_offset']=off_t.clone()
  try:reference=ns0(*cc.args,**cc.kwargs)
  finally:torch.random.set_rng_state(rng0);np.random.set_state(np0);random.setstate(rr0)
  assert signature(self)==owner0 and int(core.chemistry.tick)==clock and torch.equal(torch.random.get_rng_state(),rng0);shadow_count+=1
  ref_margin=arr(reference.v_s_pre_reset-reference.theta_eff)
  b.arguments['experimental_local_vth_offset']=off_t
  amended=ga*torch.as_tensor(gain,dtype=ga.dtype,device=ga.device).reshape(1,-1)
  b.arguments['g_ampa']=amended;out=ns0(*b.args,**b.kwargs)
  down=arr(self.down_phase_mask)>0 if getattr(self,'enable_elif_metabolic_gate',False)else np.zeros(128,dtype=bool);spikes=arr(out.s)>0
  actual_margin=arr(out.v_s_pre_reset-out.theta_eff)
  allocation.append(dict(chosen=chosen,bits=[[int(spikes[c])for c in group]for group in chosen],
      eligible=[[bool(not(refr[c]or down[c]))for c in group]for group in chosen],
      ref_margin=[[float(ref_margin[c])for c in group]for group in chosen],
      actual_margin=[[float(actual_margin[c])for c in group]for group in chosen],
      delta_margin=[[float(actual_margin[c]-ref_margin[c])for c in group]for group in chosen],
      drive=drive.tolist(),offset_l1=float(abs(off).sum()),relative_gain_l1=float(abs(gain-1.).sum()),
      ampa_delta_l1=float((amended-ga).abs().sum()),tick=int(core.moe_cortex.global_clock_tick)))
  return out
 @functools.wraps(comp0)
 def comp(self,q,prefix,pos,*args,**kw):
  nonlocal current_pos,onset,r0,z,allocation
  if self is not core:return comp0(self,q,prefix,pos,*args,**kw)
  current_pos=int(pos);onset=active is not None and current_pos==0
  if onset:r0=residual(active);z=coordinate(active);allocation=[]
  try:return comp0(self,q,prefix,pos,*args,**kw)
  finally:onset=False;r0=None
 def score_hook(owner,out,features,scores):
  if owner is not loop:return scores
  event=bool(loop.last_spike_nonzero);frames=tuple(out.zone_event_frames)
  if current_pos==0 and active is not None:
   rec=dict(source=sha256(active.encode()).hexdigest(),coordinates=z.tolist(),expected=[int(roles[active][0]=='warm'),int(roles[active][1]=='wet'),1],event=event,marker=False,observed=None)
   if allocation and frames:
    alloc=allocation[0];f=frames[0];chosen=alloc['chosen'];n=3 if arm=='global_three_spike'else 2
    bits=[[int(f.spikes_by_zone[1,0,int(c)]>0)for c in group]for group in chosen]
    assert bits==alloc['bits'],(bits,alloc)
    valid=len(chosen)==n and all(len(g)==1 for g in chosen) and all(all(g)for g in alloc['eligible'])
    observed=[g[0]for g in bits]if valid else None
    source_count=int(torch.count_nonzero(f.mesh_final_source==1))
    analog_valid=bool(valid and all(abs(alloc['delta_margin'][j][0])>1e-5 and alloc['delta_margin'][j][0]*alloc['drive'][j]>0 for j in range(2)))
    presence=bool(valid and (observed[2]==1 if n==3 else analog_valid))
    rec.update(allocation=alloc,observed=observed,source_count=source_count,analog_certificate=analog_valid,
      spike_presence=bool(valid and n==3 and observed[2]==1),marker=bool(presence and event and source_count))
   records.append(rec)
  score_log.append(dict(pos=current_pos,active=False,base=h(arr(scores)),logits=h(arr(scores))))
  return scores
 cls._prepare_language_query=prep;cls._language_token_components=comp;colcls.step=col;USNeuronPool.step=neuron
 binding=sl.bind_experimental_local_readout(loop,score_hook,lambda owner:None)
 def evaluate(which='full'):
  nonlocal phase,active,trace,pending
  phase='eval';state=core.export_runtime_state();pin0=dg();tr=torch.random.get_rng_state();nr=np.random.get_state();rr=random.getstate();ap=h(arr(A));out={};ticks=0;exact=0;restored=0
  def restore_eval():
   nonlocal exact,restored,active
   now=np.random.get_state();rng_ok=torch.equal(torch.random.get_rng_state(),tr) and now[0]==nr[0] and np.array_equal(now[1],nr[1]) and now[2:]==nr[2:] and random.getstate()==rr
   if dg()==pin0 and rng_ok:exact+=1
   else:
    core.load_runtime_state(state,remove_missing_attributes=True,_transactional=False);torch.random.set_rng_state(tr);np.random.set_state(nr);random.setstate(rr);restored+=1
   assert dg()==pin0 and h(arr(A))==ap;active=None
  cases=[('old',OLD+OLD_HELD),('held',held),('fresh',fresh),('negative',neg)]
  for key,rows in cases:
   res=[]
   for text,target in rows:
    restore_eval();start=len(score_log);clock=int(core.chemistry.tick)
    with core.evaluation_context():r=core.pure_neural_generate_response(text,max_tokens=2,use_ngrams=False,beam_width=1,branch_factor=1,release_adaptation=False);ticks+=int(core.chemistry.tick)-clock
    ids=r.get('selected_surface_token_ids',[]);eos=bool(r.get('stopped_by_learned_eos'));exp=core.encode_text(target)if target else None;res.append(dict(source=sha256(text.encode()).hexdigest(),actual=ids,target=exp,eos=eos,correct=ids==exp and eos if exp is not None else False,finish=r.get('generation_finish_reason'),score=score_log[start:]))
   out[key]=res
  restore_eval();return dict(groups=out,scores={k:sum(r['correct']for r in v)for k,v in out.items()},ticks=ticks,exact_rollback_checks=exact,full_restore_count=restored,unqualified_adapter=sum(any(x['active']for x in r['score'])for r in out.get('negative',[])))
 try:
  result=evaluate();sources={r['source']:r for r in records}
  assert len(sources)==len(records)
  total=len(held)+len(fresh)
  return dict(arm=arm,pin=basepin,physical_ticks=result['ticks'],shadow_computations=shadow_count,
              expected_sources=total,observed_sources=len(records),marker=sum(r['marker']for r in records),
              correct_tuple=sum(r['marker'] and r['observed'][:2]==r['expected'][:2]for r in records),
              records=records,evaluation=result,base_w=w0)

 finally:sl.unbind_experimental_local_readout(loop,binding);cls._prepare_language_query=prep0;cls._language_token_components=comp0;colcls.step=col0;USNeuronPool.step=ns0
def main():
 import torch,ziwago
 from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
 p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--seed',type=int,required=True);p.add_argument('--candidate-root',type=Path,required=True);p.add_argument('--arm',choices=ARMS,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();runtime=runtime_package_sha256(a.candidate_root);assert runtime==('9c9ca27b3d97e34e768c68e101c5174cf38f74789ee6baea9f83435c305d7978',233);assert Path(ziwago.__file__).resolve().parents[1]==a.candidate_root.resolve()
 for f,h0 in ASSETS.items():assert sha256((a.assets/'data/gpt2'/f).read_bytes()).hexdigest()==h0
 seed=a.seed;torch.set_num_threads(1);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);core=Flat(a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
 try:r=run(core,torch,a.checkpoint,a.arm,a.out.with_suffix('.journal.json'),runtime);a.out.write_text(json.dumps(dict(scope='P357_global_allocation_subthreshold_certificate_no_learning',seed=seed,runtime=runtime,assets=ASSETS,result=r),indent=2,sort_keys=True,allow_nan=False)+'\n')
 finally:core.close()
if __name__=='__main__':main()
