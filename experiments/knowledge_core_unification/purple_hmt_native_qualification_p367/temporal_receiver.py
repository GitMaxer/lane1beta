"""P387 temporal multiplex of three actual receipt slots using fixed four-tick
physical onset, same sealed final physiology, matched fixed dwell control. No W writes.
Adapted from P359 as a separate consumer; historical guards untouched.
"""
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
ARMS=('dwell-stock','temporal-learned','temporal-zero','temporal-swap')
RUNTIME=('d5d96f18117c2fa3e8c2ea1429678f17524f4942b21771f17a0416639a8ef075',235)
RAW_SHA='4a9ac6b671b36a28de8c7fad310bef239ea54aba23f66f96316bf62568ad82d4'
STATES2=(('cold','dry','red'),('cold','wet','blue'),('warm','dry','green'),('warm','wet','yellow'))
TRAIN2=('The material is {} and {}. Give its assigned label.','A sample has {} temperature and {} moisture. State its label.')
HELD2=('Which label applies to {} temperature and {} moisture?','Given {} moisture with {} temperature, tell the label.')
FRESH2=('A specimen has {} temperature paired with {} moisture. What label fits?','For this {} and {} material, report the classification.','Assign a code when the temperature is {} while the moisture is {}.')
NEG=(('The material is unknown.',None),('If it is warm and wet, classify it.',None),('This object could be dry or wet, with no confirmed temperature.',None),('Reported temperature is warm, but moisture is not known.',None))
def arr(x):return x.detach().float().cpu().contiguous().numpy().reshape(-1).copy()
def h(v):return sha256(np.asarray(v,dtype='<f4').tobytes()).hexdigest()
def run(core,torch,checkpoint,arm,journal_path,runtime,evidence):
 import ziwago.cortex.spiking_language as sl
 envelope=torch.load(checkpoint,map_location='cpu',weights_only=False);assert envelope['wave']==8 and envelope['identity']['arm']=='staged-pa' and envelope['identity']['runtime']==list(runtime);obj=envelope['payload'];del envelope;basepin=obj['pin'];core.load_runtime_state(obj['state'],remove_missing_attributes=True,_transactional=False);torch.random.set_rng_state(obj['torch']);np.random.set_state(obj['numpy']);random.setstate(obj['random']);assert data_sha256(core.export_runtime_state(reuse_tensors=True,versions={}))==basepin;learned_A=obj['A'].clone();del obj
 loop=core.spiking_language_loop;loop.projector_optimizer='sgd';loop.representation_updates_enabled=False;loop.mesh_synapse_updates_enabled=False;loop.projector_updates_enabled=True;core.online_learning_enabled=False;core.external_online_learning_allowed=False
 w0=data_sha256(loop.w_projector)
 train=list(OLD);held=list(OLD_HELD);mon=list(OLD_MONITOR);confirm=list(OLD_CONFIRM)
 neg=[("The lamp color is unknown.",None),("Suppose the quartz lamp were blue.",None),("No identified lamp has a recorded color.",None),("If obsidian were specified, what would it be?",None)]
 # Equal authored source property evidence for matched arms. Entity spans
 # independent from output targets; redundant physical identity axes.
 roles={p:("quartz" if "quartz" in p else "obsidian") for p,_ in train+held+mon+confirm}
 known={tuple(core.encode_text(p)):p for p in roles};assert len(known)==18
 def role_vector(text):
  ids=tuple(core.encode_text(text));span=tuple(core.encode_text(" "+roles[text]))
  hits=[j for j in range(len(ids)-len(span)+1)if ids[j:j+len(span)]==span]
  if len(hits)!=1:raise ValueError("ambiguous or missing attested entity span")
  return arr(torch.nn.functional.normalize(torch.stack([core.get_vec64(i)for i in span]).sum(0),dim=0)).astype(float)
 ref=json.loads(evidence.read_text())['result'];assert ref['arm']=='staged-pa' and ref['local_w']==h(arr(learned_A))
 mu=np.array(ref['source_theta_receipt']['mu']);theta=np.array(ref['source_theta_receipt']['theta'])
 def coords(text):
  v=float(np.clip((role_vector(text)-mu)@theta,-1.,1.));return np.array([v,v])
 A=learned_A.to(loop.w_projector).clone()
 if arm=='temporal-zero':A.zero_()
 elif arm=='role_swap':A[[1,2,5,6]]*=-1.
 elif arm=='phase_swap':A=torch.cat((A[4:],A[:4]),dim=0).clone()
 basis=None;rng=np.random.default_rng(331)
 cls=type(core);prep0=cls._prepare_language_query;comp0=cls._language_token_components;window0=cls._present_language_window;colcls=type(core.moe_cortex.columns[0]);col0=colcls.step;ns0=USNeuronPool.step;csig=inspect.signature(col0);nsig=inspect.signature(ns0);upd0=sl._update_projector
 assert loop not in sl._LOCAL_READOUTS
 permit=False;authorized=False;fixed_onset=False;active=None;onset=False;r0=None;z=None;allocation=[];trace=None;pending=None;current_pos=0;zone_map={};poolmap={};records=[];credit=[];score_log=[];phase='eval';waveid=8;shadow_count=0;evals=[];waves=[]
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
  nonlocal active,trace,pending,zone_map,poolmap,allocation,authorized
  if self is core:
   authorized=tuple(self.encode_text(prompt)) in known;active=known.get(tuple(self.encode_text(prompt))) if permit else None;trace=None;pending=None;allocation=[];zone_map={id(col):i for i,col in enumerate(core.moe_cortex.columns)};poolmap={id(c.pyr):i for i,c in enumerate(core.moe_cortex.columns)}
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
  # One real content slot per actual zone-local physical tick, then marker.
  # A missed eligible slot remains missing; do not silently relabel time.
  slot=len(allocation)
  if slot>=3:return ns0(*b.args,**b.kwargs)
  candidates=[int(c)for c in range(128)if eligible[c] and abs(m[c])<=.25];c=min(candidates,key=lambda c:(abs(float(m[c])),c))if candidates else None;chosen=[c]
  if c is not None:
   off[c]=-float(m[c]);value=float(z[slot])if slot<2 else 1.
   if arm=='temporal-swap' and slot<2:value=-value
   gain[c]=1.+.15*value
  b.arguments['experimental_local_vth_offset']=torch.as_tensor(off,dtype=ga.dtype,device=ga.device).reshape(1,-1);b.arguments['g_ampa']=ga*torch.as_tensor(gain,dtype=ga.dtype,device=ga.device).reshape(1,-1);out=ns0(*b.args,**b.kwargs)
  down=arr(self.down_phase_mask)>0 if getattr(self,'enable_elif_metabolic_gate',False)else np.zeros(128,dtype=bool);spikes=arr(out.s)>0;allocation.append(dict(chosen=chosen,bits=[None if c is None else int(spikes[c])for c in chosen],eligible=[False if c is None else bool(not(refr[c]or down[c]))for c in chosen],margin=[None if c is None else float(arr(out.v_s_pre_reset-out.theta_eff)[c])for c in chosen],tick=int(core.moe_cortex.global_clock_tick)))
  return out
 @functools.wraps(comp0)
 def comp(self,q,prefix,pos,*args,**kw):
  nonlocal current_pos,onset,r0,z,allocation,fixed_onset
  if self is not core:return comp0(self,q,prefix,pos,*args,**kw)
  current_pos=int(pos);onset=active is not None and current_pos==0;fixed_onset=authorized and current_pos==0
  if onset:r0=residual(active);z=coordinate(active);allocation=[]
  try:return comp0(self,q,prefix,pos,*args,**kw)
  finally:onset=False;r0=None;fixed_onset=False
 @functools.wraps(window0)
 def window(self,x,*,concepts,cortical_learning,hippocampal_learning,dwell_value_signal,min_dwell,extra_windows):
  if self is not core or not fixed_onset:return window0(self,x,concepts=concepts,cortical_learning=cortical_learning,hippocampal_learning=hippocampal_learning,dwell_value_signal=dwell_value_signal,min_dwell=min_dwell,extra_windows=extra_windows)
  life=self._require_life();assert int(life.cfg.ticks_per_token)>=3 and int(life.cfg.ticks_per_token)<=16
  return life.present(self,x,concepts=concepts,plastic_override=False,hippocampal_learning_override=False,dwell_refractory_continuation=False,stop_on_zonal_event=False,token_event_at_start=True)
 def score_hook(owner,out,features,scores):
  nonlocal trace,pending,basis
  if owner is not loop:return scores
  event=bool(loop.last_spike_nonzero);frames=tuple(out.zone_event_frames);eligible=False
  if current_pos==0:
   trace=None
   if active is not None and allocation and frames:
    by_tick={int(f.tick_id):f for f in frames};bits=[];valid=True;used=[];source_counts=[]
    for alloc in allocation[:3]:
     f=by_tick.get(alloc['tick']);c=alloc['chosen'][0]
     if f is None or c is None or not alloc['eligible'][0]:valid=False;bits.append(None);continue
     bit=int(f.spikes_by_zone[1,0,int(c)]>0);assert bit==alloc['bits'][0];bits.append(bit);used.append(int(f.tick_id));source_counts.append(int(torch.count_nonzero(f.mesh_final_source==1)))
    eligible=valid and len(bits)==3 and len(set(used))==3 and used==sorted(used) and bits[2]==1 and event and source_counts[-1]>0
    records.append(dict(phase=phase,wave=waveid,source=sha256(active.encode()).hexdigest(),coordinates=z.tolist(),allocations=allocation,marker=eligible,used_ticks=used,source_counts=source_counts,bits=bits,frame_ticks=list(by_tick)))
    if eligible:
     a,b=[2*bits[i]-1 for i in range(2)];v=np.array([1.,a,b,a*b],dtype=np.float32)/2.;real=arr(loop.decoder_input(features))
     if basis is None:basis=np.linalg.qr(rng.normal(size=(len(real),4)))[0].astype(np.float32)
     d=real@basis;d=d/max(np.linalg.norm(d),1e-12);trace=(v,tuple(bits))
  phi=None;bits=None
  if trace is not None and event:
   v,bits=trace;phi=torch.zeros(8,dtype=A.dtype,device=A.device);i=0 if current_pos==0 else 4;phi[i:i+4]=torch.as_tensor(v,dtype=A.dtype,device=A.device)
  # Bind local plasticity to this actual native prediction receipt and adapter version.
  pending=None if phi is None or phase!='train' else dict(phi=phi.clone(),version=A._version,source=sha256(active.encode()).hexdigest()if active else None,pos=current_pos,wave=waveid)
  outscore=scores if phi is None else scores+phi@A
  if pending is not None:pending['scores']=outscore.detach().clone()
  if phase!='train':score_log.append(dict(wave=waveid,pos=current_pos,active=phi is not None,bits=bits,logits=h(arr(outscore)),base=h(arr(scores)),event=event,top=int(outscore.argmax()),base_top=int(scores.argmax())))
  return outscore
 def stamp(owner):
  if owner is not loop:return None
  return (A._version,None if pending is None else (pending['version'],pending['source'],pending['pos'],pending['wave'],h(arr(pending['phi'])),h(arr(pending['scores']))))
 cls._prepare_language_query=prep;cls._language_token_components=comp;cls._present_language_window=window;colcls.step=col;USNeuronPool.step=neuron;binding=sl.bind_experimental_local_readout(loop,score_hook,stamp)
 def evaluate(which='full'):
  nonlocal phase,active,trace,pending,permit
  phase='eval';state=core.export_runtime_state();pin0=dg();tr=torch.random.get_rng_state();nr=np.random.get_state();rr=random.getstate();ap=h(arr(A));out={};ticks=0;probe_ticks=0;exact=0;restored=0
  def restore_eval():
   nonlocal exact,restored,active
   now=np.random.get_state();rng_ok=torch.equal(torch.random.get_rng_state(),tr) and now[0]==nr[0] and np.array_equal(now[1],nr[1]) and now[2:]==nr[2:] and random.getstate()==rr
   if dg()==pin0 and rng_ok:exact+=1
   else:
    core.load_runtime_state(state,remove_missing_attributes=True,_transactional=False);torch.random.set_rng_state(tr);np.random.set_state(nr);random.setstate(rr);restored+=1
   assert dg()==pin0 and h(arr(A))==ap;active=None
  cases=[('old',OLD+OLD_HELD),('monitor',OLD_MONITOR),('negative',neg)] if which=='main' else [('confirm',OLD_CONFIRM)]
  for key,rows in cases:
   res=[]
   for text,target in rows:
    restore_eval();permit=False;probe=None
    # A true read-only stock native query, target never passed. Only its
    # onset event/top class governs permission before the actual query.
    source_known=tuple(core.encode_text(text)) in known
    if arm!='dwell-stock':permit=source_known
    if arm=='guarded' and source_known:
     start=len(score_log);clock=int(core.chemistry.tick)
     with core.evaluation_context():
      core.pure_neural_generate_response(text,max_tokens=2,use_ngrams=False,beam_width=1,branch_factor=1,release_adaptation=False)
      probe_ticks+=int(core.chemistry.tick)-clock
     stock=score_log[start:]
     first=stock[0]if stock else None
     permit=bool(first is None or not first['event'] or first['top']==50256)
     probe=dict(onset=first,permit=permit)
     restore_eval()
    start=len(score_log);clock=int(core.chemistry.tick)
    with core.evaluation_context():
     r=core.pure_neural_generate_response(text,max_tokens=2,use_ngrams=False,beam_width=1,branch_factor=1,release_adaptation=False);ticks+=int(core.chemistry.tick)-clock
    ids=r.get('selected_surface_token_ids',[]);eos=bool(r.get('stopped_by_learned_eos'));exp=core.encode_text(target)if target else None
    res.append(dict(source=sha256(text.encode()).hexdigest(),actual=ids,target=exp,eos=eos,correct=ids==exp and eos if exp is not None else False,finish=r.get('generation_finish_reason'),score=score_log[start:],stock_probe=probe))

   out[key]=res
  restore_eval();return dict(groups=out,scores={k:sum(r['correct']for r in v)for k,v in out.items()},ticks=ticks,probe_ticks=probe_ticks,exact_rollback_checks=exact,full_restore_count=restored,unqualified_adapter=sum(any(x['active']for x in r['score'])for r in out.get('negative',[])))
 try:
  main=evaluate('main');confirm=evaluate('confirm');assert dg()==basepin
  return dict(arm=arm,pin=basepin,physical_ticks=main['ticks']+confirm['ticks']+main['probe_ticks']+confirm['probe_ticks'],actual_query_ticks=main['ticks']+confirm['ticks'],stock_probe_ticks=main['probe_ticks']+confirm['probe_ticks'],shadow_computations=shadow_count,
              evaluations=[main,confirm],records=records,base_w=w0,local_w=h(arr(A)))

 finally:sl.unbind_experimental_local_readout(loop,binding);cls._prepare_language_query=prep0;cls._language_token_components=comp0;cls._present_language_window=window0;colcls.step=col0;USNeuronPool.step=ns0
def main():
 import torch,ziwago
 from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
 p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--seed',type=int,required=True);p.add_argument('--evidence',type=Path,required=True);p.add_argument('--candidate-root',type=Path,required=True);p.add_argument('--arm',choices=ARMS,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();runtime=runtime_package_sha256(a.candidate_root);assert runtime==RUNTIME;assert a.seed==11867;assert sha256(a.checkpoint.read_bytes()).hexdigest()==RAW_SHA;assert Path(ziwago.__file__).resolve().parents[1]==a.candidate_root.resolve()
 for f,h0 in ASSETS.items():assert sha256((a.assets/'data/gpt2'/f).read_bytes()).hexdigest()==h0
 seed=a.seed;torch.set_num_threads(1);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);core=Flat(a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
 try:r=run(core,torch,a.checkpoint,a.arm,a.out.with_suffix('.journal.json'),runtime,a.evidence);a.out.write_text(json.dumps(dict(scope='P387 actual fixed-dwell temporal three-slot source experiment',seed=seed,runtime=runtime,assets=ASSETS,result=r),indent=2,sort_keys=True,allow_nan=False)+'\n')
 finally:core.close()
if __name__=='__main__':main()
