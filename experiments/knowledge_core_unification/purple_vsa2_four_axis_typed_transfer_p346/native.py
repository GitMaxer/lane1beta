"""Actual calibrated k-axis receptor source transport, no answer carrier."""
import argparse,functools,inspect,json,random
from hashlib import sha256
from pathlib import Path
import numpy as np
from ..purple_vsa2_native_acquisition_p132.native import OLD,OLD_HELD
from ..hmce.vsa2_projector.role_orientation import ASSETS
from tools.probes.prepare_wave42_source_qualification import runtime_package_sha256
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.core.neuron import USNeuronPool
ARMS=('all',)
from ..purple_vsa2_factor_cell_calibration_p295.native import FIT,HELD,FIT_LABELS,HELD_LABELS
from ..purple_vsa2_provenanced_receiver_p303.native import ROWS as EVIDENCE_ROWS,O,A,C,H,X
def arr(x):return x.detach().float().cpu().contiguous().numpy().reshape(-1).copy()
def h(v):return sha256(np.asarray(v,dtype='<f4').tobytes()).hexdigest()
def factor_ccgp(rows,key,K):
 out=[]
 for axis in range(K):
  other=[i for i in range(K)if i!=axis];contexts=sorted({tuple(r['label'][i]for i in other)for r in rows if r['group']=='fit'})
  total=correct=0;cells=[]
  for ctx in contexts:
   fit=[r for r in rows if r['group']=='fit' and tuple(r['label'][i]for i in other)==ctx and r[key]is not None and np.linalg.norm(r[key])>1e-12]
   test=[r for r in rows if r['group']=='held' and tuple(r['label'][i]for i in other)!=ctx];labels=np.array([r['label'][axis]for r in fit]);cc=0
   if set(labels)=={0,1}:
    X=np.stack([r[key]/np.linalg.norm(r[key])for r in fit]);Y=np.eye(2)[labels];W=X.T@np.linalg.solve(X@X.T+.1*np.eye(len(X)),Y)
    for r in test:
     v=r[key]
     if v is not None and np.linalg.norm(v)>1e-12:
      q=(v/np.linalg.norm(v))@W;cc+=int(abs(q[0]-q[1])>1e-10 and int(q.argmax())==r['label'][axis])
   correct+=cc;total+=len(test);cells.append(dict(context=ctx,correct=cc,n=len(test)))
  out.append(dict(axis=axis,correct=correct,n=total,contexts=cells))
 return out
def run(core,torch,checkpoint,sourceplan,capacity,seed,arm,presence_receipt,reference):
 obj=torch.load(checkpoint,map_location='cpu',weights_only=False);base=obj['state'];pin=obj['pin'];tr=obj['torch'];nr=obj['numpy'];rr=obj['random']if 'random'in obj else obj['python'];del obj
 def restore():
  core.load_runtime_state(base,remove_missing_attributes=True,_transactional=False);torch.random.set_rng_state(tr);np.random.set_state(nr);random.setstate(rr);assert data_sha256(core.export_runtime_state(reuse_tensors=True,versions={}))==pin
 sp=json.loads(sourceplan.read_text())['result'];cap=json.loads(capacity.read_text())['result'];assert sp['pin']==cap['pin']==pin and sp['gate'] and sha256(capacity.read_bytes()).hexdigest()==sp['capacity_sha'];p=sp['plan'];theta=np.array(sp['source_theta']);mu=np.array(sp['source_mu']);D=np.array(p['drive']);content_cells=np.array(p['cells']);presence=next(x for x in sorted(cap['robust_local_cells'],key=lambda x:(-x['width'],x['cell']))if x['cell']not in content_cells)
 pr=json.loads(presence_receipt.read_text())['result'];assert pr['pin']==pin and pr['summary']['held']['presence_correct']>=29 and pr['summary']['negative']['presence_spikes']==0 and pr['summary']['partial']['presence_spikes']==0 and sum(x['correct']for x in pr['old'])==6
 cells=np.array([*content_cells,presence['cell']]);K=5;fixed=np.array([*p['offsets'],presence['offset']],dtype=np.float32);assert theta.shape==(64,4) and D.shape==(4,4) and max(abs(fixed))<=.25
 restore();w0=data_sha256(core.spiking_language_loop.w_projector);op=data_sha256((core.vsa_encoder.w_proj,core.vsa_encoder.base_active_bins,core.vsa_encoder.hashed_sdr.micro_weights));cls=type(core);colcls=type(core.moe_cortex.columns[0]);step0=colcls.step;dist0=cls._language_token_distribution;neuron0=USNeuronPool.step;csig=inspect.signature(step0);nsig=inspect.signature(neuron0);zone_map={};poolmap={};onset=False;active=None;r0=None;drive=None;offset=None;records=[];margins=[];ticks=0
 pstrip=" .,!?;:'()[]{}"+chr(34);ach_stop={'the','a','an','to','of','in','on','is','are','was','were','and','or','for','with','that','this','it','do','can','you','what','how','why','where','when','who','tell','me','about'}
 def residual(text):
  ids=core.clause_content_ids(core.encode_text(text)) or core.encode_text(text)
  def analog(n):
   vs=[]
   for j,i in enumerate(ids):
    w=core.decode_token(i).strip(pstrip).lower();gain=3.5*(1+.15*j/max(1,len(ids))) if len(w)>=n and w not in ach_stop else .25;vs.append(core.get_vec64(i)*gain)
   return torch.nn.functional.normalize(torch.stack(vs).sum(0),dim=0)
  return analog(3)-analog(4)
 role_lex=({'warm','cold'},{'dry','wet'},{'dim','bright'},{'small','large'})
 def spanvec(text,j):
  ids=[i for i in core.encode_text(text) if core.decode_token(i).strip(pstrip).lower()in role_lex[j]]
  assert len(ids)==1,(text,j,ids)
  return arr(core.get_vec64(ids[0])).astype(float)
 role_mu=[];role_theta=[];Y=2*np.asarray(sp['fit_labels'])-1
 for j in range(4):
  X=np.stack([spanvec(text,j)for text in sp['fit_sources']]);center=X.mean(0);Z=X-center;role_mu.append(center);role_theta.append(np.linalg.solve(Z.T@Z+.01*np.eye(64),Z.T@Y[:,j]))
 def coordinate(text):
  if mode=='typed' and active is not None and all(x==O for x in active['status']):
   return np.clip(np.array([(spanvec(text,j)-role_mu[j])@role_theta[j]for j in range(4)]),-1.,1.)
  v=arr(torch.nn.functional.normalize(torch.stack([core.get_vec64(i)for i in core.encode_text(text)]).sum(0),dim=0));return np.clip((v-mu)@theta,-1.,1.)
 @functools.wraps(step0)
 def colstep(self,*args,**kw):
  if not onset or zone_map.get(id(self))!=1:return step0(self,*args,**kw)
  b=csig.bind(self,*args,**kw);b.apply_defaults();assert b.arguments['learn'] is False;x=b.arguments['x_ff'];scale=x.norm(dim=-1,keepdim=True);b.arguments['x_ff']=torch.nn.functional.normalize(x+r0.to(x)*scale,dim=-1)*scale;return step0(*b.args,**b.kwargs)
 @functools.wraps(neuron0)
 def neuron(self,*args,**kw):
  if not onset or poolmap.get(id(self))!=1:return neuron0(self,*args,**kw)
  b=nsig.bind(self,*args,**kw);b.apply_defaults();g=b.arguments['g_ampa'];b.arguments['experimental_local_vth_offset']=torch.as_tensor(offset,dtype=g.dtype,device=g.device).reshape(1,-1);fac=torch.ones_like(g)
  for j,c in enumerate(cells):fac[:,c]=1.+float(drive[j])
  b.arguments['g_ampa']=g*fac
  refr=self.refr.detach().clone()>0;out=neuron0(*b.args,**b.kwargs);down=self.down_phase_mask if getattr(self,'enable_elif_metabolic_gate',False)else torch.zeros_like(refr,dtype=torch.bool);m=arr(out.v_s_pre_reset-out.theta_eff)
  margins.append(dict(source=active['source'],margin=m[cells].tolist(),eligible=(arr(~(refr|down))[cells]>0).tolist(),actual_bits=(arr(out.s)[cells]>0).astype(int).tolist(),g_before=arr(g)[cells].tolist(),g_after=arr(g*fac)[cells].tolist()))
  return out
 @functools.wraps(dist0)
 def dist(self,q,prefix,pos,*args,**kw):
  nonlocal onset,r0,drive,offset,current_pos
  current_pos=int(pos);onset=self is core and active is not None and int(pos)==0
  if onset:
   r0=residual(active['text']);z=coordinate(active['text']);use=np.array([x==O for x in active['status']]);v=np.where(use,z,0.);cdrive=np.where(use,D@v,0.);cdrive/=max(1.,float(np.max(np.abs(cdrive)))/.15)
   valid=bool(use.all());present=valid
   drive=np.array([*cdrive,.15 if present else 0.]);offset=np.zeros(128,dtype=np.float32);offset[cells]=np.array([*np.where(use,fixed[:4],0.),fixed[4]if present else 0.])
   active['coordinate']=z.tolist();active['drive']=drive.tolist();active['offset']=offset[cells].tolist();active['expected_presence']=int(valid)
  try:ret=dist0(self,q,prefix,pos,*args,**kw)
  finally:onset=False;r0=None
  drive=None;return ret
 # Readout experimental microbank, learned only from real frozen native physical replay.
 # The base native predictor remains intact and no token mask is introduced.
 loop=core.spiking_language_loop;loopcls=type(loop);predict0=loopcls.predict;mode='capture';current_pos=0;trace=None;capture=[];local_calls=[];target_ids=[];weights={};basis=None;actual_total=0
 rng=np.random.default_rng(325)
 @functools.wraps(predict0)
 def predict(self,cortical_out,token_ids,*args,**kw):
  nonlocal trace,basis
  score=predict0(self,cortical_out,token_ids,*args,**kw)
  if self is not loop or len(token_ids)!=50257:return score
  frames=tuple(getattr(cortical_out,'zone_event_frames',()));event=bool(loop.last_spike_nonzero)
  if current_pos==0:
   trace=None
   if frames and event:
    f=frames[0];bits=[int(f.spikes_by_zone[1,0,int(c)]>0)for c in cells];present=bool(bits[4]) and bool(torch.count_nonzero(f.mesh_final_source==1))
    if present:
     a=np.array([2*x-1 for x in bits[:4]]);b=np.roll(a,1)
     def walsh(z):return np.array([np.prod([z[i]for i in range(4)if (mask>>i)&1])for mask in range(16)],dtype=np.float32)/4.
     v=walsh(a);sw=walsh(b)
     real=arr(loop.decoder_input(loop.last_features))
     if basis is None:basis=np.linalg.qr(rng.normal(size=(len(real),16)))[0].astype(np.float32)
     z=real@basis;z=z/max(np.linalg.norm(z),1e-12);trace=(v,sw,z,tuple(bits))
  if not event or trace is None:
   if mode!='capture':local_calls.append(dict(pos=current_pos,adapter_active=False,base_sha=h(arr(score)),new_sha=h(arr(score)),real_event=event))
   return score
  v,sw,z,bits=trace;phase=0 if current_pos==0 else 1
  def feature(vec0):
   f=np.zeros(32,dtype=np.float32);f[16*phase:16*phase+16]=vec0;return f
  fs,fd,fc=feature(v),feature(z),feature(sw)
  if mode=='capture':
   if current_pos<len(target_ids):
    capture.append(dict(source=active['source']if active else None,pos=current_pos,structured=fs,dense=fd,base=arr(score),target=int(token_ids.index(target_ids[current_pos])),bits=bits,logit_sha=h(arr(score))))
   return score
  if mode=='base':
   local_calls.append(dict(pos=current_pos,adapter_active=False,base_sha=h(arr(score)),new_sha=h(arr(score)),real_event=event,bits=bits));return score
  row=fd if mode=='dense'else fc if mode=='swap'else fs;W=weights['structured'if mode=='swap'else mode]
  residual=torch.as_tensor(row,dtype=score.dtype,device=score.device)@W.to(score);new=score+residual
  local_calls.append(dict(source=active['source']if active else None,pos=current_pos,bits=bits,adapter_active=True,real_event=event,base_sha=h(arr(score)),residual_sha=h(arr(residual)),new_sha=h(arr(new))))
  return new
 colcls.step=colstep;USNeuronPool.step=neuron;cls._language_token_distribution=dist;loopcls.predict=predict
 def prepare(text,status,label=None):
  nonlocal active,trace,zone_map,poolmap,current_pos
  restore();zone_map={id(col):i for i,col in enumerate(core.moe_cortex.columns)};poolmap={id(c.pyr):i for i,c in enumerate(core.moe_cortex.columns)};trace=None;current_pos=0
  active=dict(group='source',text=text,source=sha256(text.encode()).hexdigest(),label=label,status=status)if status is not None else None
 # Deterministic disjoint single-token label set; selection on tokenizer only, not source outcomes.
 from ziwago.app import tokenizer
 vv,mm,_=tokenizer._worker_bpe_state();scratch={}
 pool=('red','blue','green','yellow','orange','purple','pink','brown','gray','silver','gold','circle','square','triangle','star','diamond','stone','wood','metal','paper','river','cloud','sun','moon','apple','pear')
 labelwords=[]
 for word in pool:
  ids=[i for piece in tokenizer._GPT2_PAT.findall(" "+word)for i in tokenizer._bpe_encode_piece(piece,vv,mm,scratch)]
  if len(ids)==1 and ids[0]not in [x[1]for x in labelwords]:labelwords.append((word,ids[0]))
  if len(labelwords)==16:break
 assert len(labelwords)==16
 def target(lab):return labelwords[sum(int(b)<<(3-i)for i,b in enumerate(lab))][0]
 fit=[(t,target(lab))for t,lab in zip(sp['fit_sources'],sp['fit_labels'])];held=[(t,target(lab))for t,lab in zip(sp['held_sources'],sp['held_labels'])]
 from itertools import product
 states=list(product(('warm','cold'),('dry','wet'),('dim','bright'),('small','large')))
 fresh=[(t,target([(i>>k)&1 for k in (3,2,1,0)]))for i,(a,b,c,d) in enumerate(states) for t in (f'Observed specimen: temperature {a}; moisture {b}; light {c}; size {d}.',f'The object has {c} illumination, {d} size, {a} temperature and {b} moisture.')];assert len(fresh)==32 and not set(t for t,_ in fresh)&set(t for t,_ in fit+held)
 try:
  for text,target in fit:
   prepare(text,(O,O,O,O));target_ids=core.encode_text(target)+[core.eos_token_id];r=core.teacher_forced_likelihood(text,target,native_trace_diagnostics=True);actual_total+=r.get('measured_physical_ticks',0);active=None
  counts={p:sum(r['pos']==p for r in capture)for p in (0,1)};print('capture actual eligible',counts,flush=True);assert counts[0]>=24
  # Full-vocabulary residual CE on actual source-gated physical features and base native scores; no held tuning.
  B=torch.as_tensor(np.stack([r['base']for r in capture]),dtype=torch.float32);Y=torch.tensor([r['target']for r in capture]);training={}
  # Equal 96 norm cap, full-vocabulary passive-aggressive halfspace correction.
  # The only rival used is the actual highest non-target full-vocabulary score.
  for k in ('wide',):
   X=torch.as_tensor(np.stack([r['structured']for r in capture]),dtype=torch.float32);required=1. if k=='structured' else 4.
   W=torch.zeros((32,50257))
   # Deterministic cyclic training; no held examples and no target at inference.
   with torch.no_grad():
    for epoch in range(30):
     for i in np.random.default_rng(333+epoch).permutation(len(Y)):
      x=X[i];y=int(Y[i]);scores=B[i]+x@W;target=float(scores[y]);scores[y]=-torch.inf;rival=int(scores.argmax());gap=required+float(scores[rival])-target
      if gap>0:
       tau=min(8.,gap/max(2.*float(x.square().sum()),1e-12));W[:,y].add_(x,alpha=tau);W[:,rival].add_(x,alpha=-tau)
       W.mul_(min(1.,96./max(float(W.norm()),1e-12)))
   with torch.no_grad():
    scores=B+X@W;loss=torch.nn.functional.cross_entropy(scores,Y);correct=int((scores.argmax(1)==Y).sum());gap=scores.gather(1,Y[:,None]).flatten()-scores.scatter(1,Y[:,None],-torch.inf).max(1).values
    weights[k]=W.detach();training[k]=dict(loss=float(loss),accuracy=correct,norm=float(W.norm()),pin=h(arr(W)),margin_min=float(gap.min()),margin_median=float(gap.median()),margin_positive=int((gap>=required-.001).sum()),required_margin=required)
   print('fit only',k,training[k],flush=True)
  reference_result=json.loads(reference.read_text())['result'];assert training['wide']['pin']==reference_result['training']['wide']['pin'];weights['typed']=weights['wide'];results={};expected_old=OLD+OLD_HELD
  for mode0 in ('typed',):
   mode=mode0;rows=[]
   cases=[('fresh',t,y,(O,O,O,O))for t,y in fresh]+[('old',t,y,None)for t,y in expected_old]
   cases += [('unqualified',t,None,(X,X,X,X))for t,st,_,_,ex in EVIDENCE_ROWS if O not in st][:6]
   for group,text,target,status in cases:
    prepare(text,status);target_ids=[];base_calls=len(local_calls);start=int(core.chemistry.tick)
    with core.evaluation_context():out=core.pure_neural_generate_response(text,max_tokens=2,use_ngrams=False,beam_width=1,branch_factor=1,release_adaptation=False);actual_total+=int(core.chemistry.tick)-start
    ids=out.get('selected_surface_token_ids',[]);eos=bool(out.get('stopped_by_learned_eos'));exp=core.encode_text(target)if target else None
    rows.append(dict(group=group,source=sha256(text.encode()).hexdigest(),target=exp,actual=ids,eos=eos,correct=ids==exp and eos if exp is not None else False,finish=out.get('generation_finish_reason'),local_calls=local_calls[base_calls:],fact_authority=False if target is None else None));active=None
    print(mode,group,ids,eos,flush=True)
   results[mode]=dict(rows=rows,scores={g:sum(x['correct']for x in rows if x['group']==g)for g in ('held','fresh','old')},unsupported=sum(bool(x['actual'])for x in rows if x['group']=='unqualified'),unqualified_adapter=sum(any(y['adapter_active']for y in x['local_calls'])for x in rows if x['group']=='unqualified'))
 finally:active=None;colcls.step=step0;USNeuronPool.step=neuron0;cls._language_token_distribution=dist0;loopcls.predict=predict0;restore()
 assert data_sha256(core.spiking_language_loop.w_projector)==w0 and data_sha256((core.vsa_encoder.w_proj,core.vsa_encoder.base_active_bins,core.vsa_encoder.hashed_sdr.micro_weights))==op
 ref={(r['group'],r['source']):r for r in reference_result['results']['wide']['rows']};parity={}
 for g in ('old','unqualified'):
  rr=[x for x in results['typed']['rows']if x['group']==g];refs=[ref[(g,x['source'])]for x in rr];parity[g]=dict(n=len(rr),outputs=sum(x['actual']==y['actual']and x['eos']==y['eos']for x,y in zip(rr,refs)),exact_logits=sum([v['new_sha']for v in x['local_calls']]==[v['new_sha']for v in y['local_calls']]for x,y in zip(rr,refs)))
 return dict(pin=pin,physical_ticks=actual_total,frozen_w=w0,labelwords=labelwords,capture_counts=counts,training=training,results=results,parity=parity,prior_fresh=reference_result['results']['wide']['scores']['fresh'],role_source_theta=[x.tolist()for x in role_theta],role_source_mu=[x.tolist()for x in role_mu],gate=results['typed']['scores']['fresh']>=reference_result['results']['wide']['scores']['fresh'] and parity['old']['exact_logits']==6 and results['typed']['unqualified_adapter']==0)

def main():
 import torch,ziwago
 from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
 p=argparse.ArgumentParser();p.add_argument('--reference',type=Path,required=True);p.add_argument('--presence-receipt',type=Path,required=True);p.add_argument('--assets',type=Path,required=True);p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--source-plan',type=Path,required=True);p.add_argument('--capacity',type=Path,required=True);p.add_argument('--seed',type=int,required=True);p.add_argument('--candidate-root',type=Path,required=True);p.add_argument('--arm',choices=ARMS,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();runtime=runtime_package_sha256(a.candidate_root);assert runtime==('537a586ebdb5c15086690c983209b98ac1017f3908178c6932cf8293003a043f',233);assert Path(ziwago.__file__).resolve().parents[1]==a.candidate_root.resolve()
 for f,h0 in ASSETS.items():assert sha256((a.assets/'data/gpt2'/f).read_bytes()).hexdigest()==h0
 seed=a.seed;torch.set_num_threads(1);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);core=Flat(a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
 try:r=run(core,torch,a.checkpoint,a.source_plan,a.capacity,seed,a.arm,a.presence_receipt,a.reference);a.out.write_text(json.dumps(dict(scope='P346_four_axis_typed_transfer',runtime=runtime,assets=ASSETS,result=r),indent=2,sort_keys=True,allow_nan=False)+'\n')
 finally:core.close()
if __name__=='__main__':main()
