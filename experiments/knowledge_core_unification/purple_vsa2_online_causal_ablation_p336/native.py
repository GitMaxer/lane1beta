"""Experimental native online role-allocated physical microbank. No base W writes."""
import argparse,copy,functools,inspect,json,random
from hashlib import sha256
from pathlib import Path
import numpy as np
from ..purple_vsa2_global_margin_trial_p251.native import STATES2,TRAIN2,HELD2
from ..purple_vsa2_native_acquisition_p132.native import OLD,OLD_HELD
from ..purple_vsa2_native_wave_resume_p278.journal import WaveJournal
from ..hmce.vsa2_projector.role_orientation import ASSETS
from tools.probes.prepare_wave42_source_qualification import runtime_package_sha256
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.core.neuron import USNeuronPool
from ziwago.app.data import TokenizedDialogPair
ARMS=('adaptive-structured',)
def arr(x):return x.detach().float().cpu().contiguous().numpy().reshape(-1).copy()
def h(v):return sha256(np.asarray(v,dtype='<f4').tobytes()).hexdigest()
def run(core,torch,checkpoint,sourceplan,receiver,capacity,arm,journal_path,runtime,trained_journal,trained_result):
 import ziwago.cortex.spiking_language as sl
 obj=torch.load(checkpoint,map_location='cpu',weights_only=False);basepin=obj['pin'];core.load_runtime_state(obj['state'],remove_missing_attributes=True,_transactional=False);torch.random.set_rng_state(obj['torch']);np.random.set_state(obj['numpy']);random.setstate(obj['random']);assert data_sha256(core.export_runtime_state(reuse_tensors=True,versions={}))==basepin;del obj
 loop=core.spiking_language_loop;loop.projector_optimizer='sgd';loop.representation_updates_enabled=False;loop.mesh_synapse_updates_enabled=False;loop.projector_updates_enabled=True;core.online_learning_enabled=False;core.external_online_learning_allowed=False
 w0=data_sha256(loop.w_projector);train=[(t.format(a,b),label)for a,b,label in STATES2 for t in TRAIN2];held=[(HELD2[0].format(a,b),label)for a,b,label in STATES2]+[(HELD2[1].format(b,a),label)for a,b,label in STATES2];known={tuple(core.encode_text(p)):p for p,t in train+held};assert len(known)==16
 sp=json.loads(sourceplan.read_text())['result'];cp=json.loads(receiver.read_text())['result'];cap=json.loads(capacity.read_text())['result'];assert sp['pin']==cp['pin']==cap['pin']==basepin and cp['gate'];p=cp['plan'];theta=np.array(sp['source_theta']);mu=np.array(sp['source_mu']);D=np.array(p['drive']);fixed_cells=[73,92,74];fixed_offset=np.array([*p['offsets'],next(v['offset']for v in cap['minimal_local_plan']if v['cell']==74)])
 A=torch.zeros((8,50257),dtype=loop.w_projector.dtype,device=loop.w_projector.device);basis=None;rng=np.random.default_rng(331)
 cls=type(core);prep0=cls._prepare_language_query;comp0=cls._language_token_components;colcls=type(core.moe_cortex.columns[0]);col0=colcls.step;ns0=USNeuronPool.step;csig=inspect.signature(col0);nsig=inspect.signature(ns0);upd0=sl._update_projector
 assert sl._EXPERIMENTAL_RECEIVER_HOOK is None and sl._EXPERIMENTAL_RECEIVER_STAMP is None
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
  v=arr(torch.nn.functional.normalize(torch.stack([core.get_vec64(i)for i in core.encode_text(text)]).sum(0),dim=0));return np.clip((v-mu)@theta,-1.,1.)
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
  if arm=='fixed-structured':
   chosen=fixed_cells.copy();cg=(D@z)[:2]
   for i,c in enumerate(chosen):off[c]=fixed_offset[i];gain[c]=1.+(float(cg[i])if i<2 else .40)
  else:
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
   for i in range(3):
    candidates=[int(c)for c in np.arange(i,128,3)if eligible[c] and abs(m[c])<=.25];c=min(candidates,key=lambda c:(abs(float(m[c])),c))if candidates else None;chosen.append(c)
    if c is not None:off[c]=-float(m[c]);gain[c]=1.+.15*(float(z[i])if i<2 else 1.)
  b.arguments['experimental_local_vth_offset']=torch.as_tensor(off,dtype=ga.dtype,device=ga.device).reshape(1,-1);b.arguments['g_ampa']=ga*torch.as_tensor(gain,dtype=ga.dtype,device=ga.device).reshape(1,-1);out=ns0(*b.args,**b.kwargs)
  down=arr(self.down_phase_mask)>0 if getattr(self,'enable_elif_metabolic_gate',False)else np.zeros(128,dtype=bool);spikes=arr(out.s)>0;allocation.append(dict(chosen=chosen,bits=[None if c is None else int(spikes[c])for c in chosen],eligible=[False if c is None else bool(not(refr[c]or down[c]))for c in chosen],margin=[None if c is None else float(arr(out.v_s_pre_reset-out.theta_eff)[c])for c in chosen],tick=int(core.moe_cortex.global_clock_tick)))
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
  nonlocal trace,pending,basis
  if owner is not loop:return scores
  event=bool(loop.last_spike_nonzero);frames=tuple(out.zone_event_frames);eligible=False
  if current_pos==0:
   trace=None
   if active is not None and allocation and frames:
    alloc=allocation[0];f=frames[0];chosen=alloc['chosen'];valid=all(c is not None for c in chosen) and all(alloc['eligible'])
    bits=[None if c is None else int(f.spikes_by_zone[1,0,int(c)]>0)for c in chosen]
    assert bits==alloc['bits'],(bits,alloc)
    eligible=valid and bits[2]==1 and event and bool(torch.count_nonzero(f.mesh_final_source==1))
    records.append(dict(phase=phase,wave=waveid,source=sha256(active.encode()).hexdigest(),coordinates=z.tolist(),allocation=alloc,marker=eligible,source_count=int(torch.count_nonzero(f.mesh_final_source==1))))
    if eligible:
     a,b=[2*bits[i]-1 for i in range(2)];v=np.array([1.,a,b,a*b],dtype=np.float32)/2.;real=arr(loop.decoder_input(features))
     if basis is None:basis=np.linalg.qr(rng.normal(size=(len(real),4)))[0].astype(np.float32)
     d=real@basis;d=d/max(np.linalg.norm(d),1e-12);trace=(d if arm=='adaptive-dense'else v,tuple(bits))
  phi=None;bits=None
  if trace is not None and event:
   v,bits=trace;phi=torch.zeros(8,dtype=A.dtype,device=A.device);i=0 if current_pos==0 else 4;phi[i:i+4]=torch.as_tensor(v,dtype=A.dtype,device=A.device)
  # Bind local plasticity to this actual native prediction receipt and adapter version.
  pending=None if phi is None or phase!='train' else dict(phi=phi.clone(),version=A._version,source=sha256(active.encode()).hexdigest()if active else None,pos=current_pos,wave=waveid)
  outscore=scores if phi is None else scores+phi@A
  if phase!='train':score_log.append(dict(wave=waveid,pos=current_pos,active=phi is not None,bits=bits,logits=h(arr(outscore)),base=h(arr(scores))))
  return outscore
 def stamp(owner):
  if owner is not loop:return None
  return (A._version,None if pending is None else (pending['version'],pending['source'],pending['pos'],pending['wave'],h(arr(pending['phi']))))
 def update(weights,features,error,gain,**kw):
  nonlocal pending
  assert weights is loop.w_projector and kw.get('optimizer')=='sgd' and kw.get('weight_decay',0.)==0.
  rec=pending;pending=None
  if rec is None:return 0.,0.
  assert phase=='train' and rec['version']==A._version and rec['wave']==waveid and rec['pos']==current_pos
  before=A.clone();raw,applied=upd0(A,rec['phi'],error,12.*gain,**kw)
  with torch.no_grad():A.mul_(min(1.,24./max(float(A.norm()),1e-12)))
  actual=float((A-before).norm());credit.append(dict(wave=waveid,source=rec['source'],pos=current_pos,gain=float(gain),local_gain=12.*float(gain),raw=raw,applied=actual))
  return raw,actual
 cls._prepare_language_query=prep;cls._language_token_components=comp;colcls.step=col;USNeuronPool.step=neuron;sl._EXPERIMENTAL_RECEIVER_HOOK=score_hook;sl._EXPERIMENTAL_RECEIVER_STAMP=stamp;sl._update_projector=update
 def evaluate():
  nonlocal phase,active,trace,pending
  phase='eval';state=core.export_runtime_state();pin0=dg();tr=torch.random.get_rng_state();nr=np.random.get_state();rr=random.getstate();ap=h(arr(A));out={};ticks=0
  def restore_eval():
   core.load_runtime_state(state,remove_missing_attributes=True,_transactional=False);torch.random.set_rng_state(tr);np.random.set_state(nr);random.setstate(rr);assert dg()==pin0 and h(arr(A))==ap;active=None
  for key,rows in [('old',OLD+OLD_HELD),('new',train),('held',held),('negative',[('The material is unknown.',None),('If it is warm and wet, classify it.',None)])]:
   res=[]
   for text,target in rows:
    restore_eval();start=len(score_log);clock=int(core.chemistry.tick)
    with core.evaluation_context():r=core.pure_neural_generate_response(text,max_tokens=2,use_ngrams=False,beam_width=1,branch_factor=1,release_adaptation=False);ticks+=int(core.chemistry.tick)-clock
    ids=r.get('selected_surface_token_ids',[]);eos=bool(r.get('stopped_by_learned_eos'));exp=core.encode_text(target)if target else None;res.append(dict(source=sha256(text.encode()).hexdigest(),actual=ids,target=exp,eos=eos,correct=ids==exp and eos if exp is not None else False,finish=r.get('generation_finish_reason'),score=score_log[start:]))
   out[key]=res
  restore_eval();return dict(groups=out,scores={k:sum(r['correct']for r in v)for k,v in out.items()},ticks=ticks,unqualified_adapter=sum(any(x['active']for x in r['score'])for r in out['negative']))
 # Load the already sealed P332 native training receipt, never train or
 # select a new state. The original source-code SHA is verified independently.
 original=Path(__file__).parents[1]/'purple_vsa2_local_credit_gain_p332'/'native.py'
 identity=dict(base=basepin,runtime=list(runtime),arm='adaptive-structured',source=sha256(sourceplan.read_bytes()).hexdigest(),cal=sha256(receiver.read_bytes()).hexdigest(),script=sha256(original.read_bytes()).hexdigest())
 j=WaveJournal(trained_journal,identity)
 try:
  result=json.loads(trained_result.read_text())['result'];assert result['gate'] and result['base_w']==w0 and result['pin']==basepin
  completed,payload=j.load(torch);assert completed==8
  core.load_runtime_state(payload['state'],remove_missing_attributes=True,_transactional=False);torch.random.set_rng_state(payload['torch']);np.random.set_state(payload['numpy']);random.setstate(payload['random']);assert dg()==payload['pin'];A.copy_(payload['A']);basis=payload['basis'];trained=A.clone();assert h(arr(trained))==result['local_w'];trained_state=payload['pin'];del payload
  controls={'learned':trained,'zero':torch.zeros_like(trained),'role_swap':trained[[0,2,1,3,4,6,5,7]],'phase_swap':trained[[4,5,6,7,0,1,2,3]]}
  evals={};waveid=8
  for k,w in controls.items():
   A.copy_(w);assert dg()==trained_state and data_sha256(loop.w_projector)==w0
   e=evaluate();e['A_sha']=h(arr(A));e['A_norm']=float(A.norm());evals[k]=e;print(k,e['scores'],flush=True)
   assert dg()==trained_state and data_sha256(loop.w_projector)==w0
  base=evals['learned'];assert base['scores']['old']==6 and base['scores']['new']==8 and base['scores']['held']==8
  onset_parity={}
  for k,e in evals.items():
   checked=0;exact=0
   for g,rows in e['groups'].items():
    for x,y in zip(rows,base['groups'][g]):
     assert x['source']==y['source']
     xx=[v for v in x['score']if v['pos']==0];yy=[v for v in y['score']if v['pos']==0]
     assert len(xx)==len(yy)==1
     checked+=1;exact+=int(xx[0]['base']==yy[0]['base'] and xx[0]['bits']==yy[0]['bits'] and xx[0]['active']==yy[0]['active'])
   onset_parity[k]=dict(exact=exact,n=checked)
  A.copy_(trained);assert h(arr(A))==result['local_w']
  return dict(physical_ticks=sum(e['ticks']for e in evals.values()),training_result_sha=sha256(trained_result.read_bytes()).hexdigest(),source_checkpoint=basepin,trained_state=trained_state,base_w=w0,local_w=h(arr(A)),onset_parity=onset_parity,results=evals,shadow_computations=shadow_count,records=records,gate=all(v['exact']==v['n']for v in onset_parity.values())and evals['zero']['scores']['held']<base['scores']['held'] and evals['role_swap']['scores']['held']<base['scores']['held'])

 finally:sl._EXPERIMENTAL_RECEIVER_HOOK=None;sl._EXPERIMENTAL_RECEIVER_STAMP=None;sl._update_projector=upd0;cls._prepare_language_query=prep0;cls._language_token_components=comp0;colcls.step=col0;USNeuronPool.step=ns0
def main():
 import torch,ziwago
 from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
 p=argparse.ArgumentParser();p.add_argument('--trained-journal',type=Path,required=True);p.add_argument('--trained-result',type=Path,required=True);p.add_argument('--assets',type=Path,required=True);p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--source-plan',type=Path,required=True);p.add_argument('--receiver',type=Path,required=True);p.add_argument('--capacity',type=Path,required=True);p.add_argument('--candidate-root',type=Path,required=True);p.add_argument('--arm',choices=ARMS,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();runtime=runtime_package_sha256(a.candidate_root);assert runtime==('82d00931823563dfea470699babade0b234ea4fac18f81ea13c90697cecfd1f8',233);assert Path(ziwago.__file__).resolve().parents[1]==a.candidate_root.resolve()
 for f,h0 in ASSETS.items():assert sha256((a.assets/'data/gpt2'/f).read_bytes()).hexdigest()==h0
 seed=11867;torch.set_num_threads(1);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);core=Flat(a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
 try:r=run(core,torch,a.checkpoint,a.source_plan,a.receiver,a.capacity,a.arm,a.out.with_suffix('.journal.json'),runtime,a.trained_journal,a.trained_result);a.out.write_text(json.dumps(dict(scope='P336_online_causal_ablation',runtime=runtime,assets=ASSETS,result=r),indent=2,sort_keys=True,allow_nan=False)+'\n')
 finally:core.close()
if __name__=='__main__':main()
