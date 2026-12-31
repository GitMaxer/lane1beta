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
from ..purple_vsa2_alias_evidence_lifecycle_p318.memory import Memory,Evidence,digest
from ..purple_vsa2_source_span_plan_p266.plan import make_plan
from ziwago.app import tokenizer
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
def run(core,torch,checkpoint,sourceplan,receiver,capacity,seed,arm,presence_receipt,bank_receipt):
 obj=torch.load(checkpoint,map_location='cpu',weights_only=False);base=obj['state'];pin=obj['pin'];tr=obj['torch'];nr=obj['numpy'];rr=obj['random']if 'random'in obj else obj['python'];del obj
 def restore():
  core.load_runtime_state(base,remove_missing_attributes=True,_transactional=False);torch.random.set_rng_state(tr);np.random.set_state(nr);random.setstate(rr);assert data_sha256(core.export_runtime_state(reuse_tensors=True,versions={}))==pin
 sp=json.loads(sourceplan.read_text())['result'];cp=json.loads(receiver.read_text())['result'];cap=json.loads(capacity.read_text())['result'];assert sp['pin']==cp['pin']==cap['pin']==pin and cp['gate'] and sha256(sourceplan.read_bytes()).hexdigest()==cp['source_plan_sha'];p=cp['plan'];theta=np.array(sp['source_theta']);mu=np.array(sp['source_mu']);D=np.array(p['drive']);content_cells=np.array(p['cells']);presence=next(x for x in cap['minimal_local_plan']if x['cell']==74);assert presence['baseline_gain']==.25;pr=json.loads(presence_receipt.read_text())['result'];assert pr['pin']==pin and pr['summary']['held']['presence_correct']==8 and pr['summary']['negative']['presence_spikes']==0
 cells=np.array([*content_cells,74]);K=3;fixed=np.array([*p['offsets'],presence['offset']],dtype=np.float32);assert theta.shape==(64,2) and D.shape==(4,2) and max(abs(fixed))<=.25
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
 bank=json.loads(bank_receipt.read_text())['result'];assert bank['pin']==pin and bank['results']['structured']['scores']['held']>=6 and bank['old_exact']['structured']==6 and bank['results']['structured']['unqualified_adapter']==0
 # Independent observed instrument alias facts in an authoritative revisioned M.
 observations=[Evidence('material',role,alias,'instrument-registry',0,'observed',canonical,digest(['external observed convention',role,alias,canonical]))for role,alias,canonical in [('temperature','low','cold'),('temperature','high','warm'),('moisture','low','dry'),('moisture','high','wet')]]
 m0=Memory.initial();m1=m0.revise(observations,expected=m0.sha);m2=m1.revise([Evidence('material','temperature','low','instrument-registry',1,'observed','warm',digest(['observed registry revision','temperature','low','warm']))],expected=m1.sha);m3=m2.revise([Evidence('material','temperature','low','instrument-registry',2,'observed','cold',digest(['observed registry correction','temperature','low','cold']))],expected=m2.sha);memories={'before':m0,'acquired':m1,'revision':m2,'reversal':m3};mpins={k:v.sha for k,v in memories.items()}
 tokpin=sha256(json.dumps(ASSETS,sort_keys=True,separators=(',',':')).encode()).hexdigest();vocab,merges,cache=tokenizer._worker_bpe_state();split=tokenizer._GPT2_PAT.findall;enc=lambda x:tokenizer._bpe_encode_piece(x,vocab,merges,cache);mphase=None;current_case=None
 def coordinate(text):
  ids=core.encode_text(text)
  if mphase is not None and current_case is not None and current_case['scope']=='material':
   plan=make_plan(text,tokpin,split,enc,ids,core.CONTENT_STOP);replacements={};statuses=[];evidence=[];mem=memories[mphase]
   assert plan.input_digest==active['source']
   for axis,(word,role) in enumerate(zip(current_case['words'],('temperature','moisture'))):
    pre,_,occ=word.partition('#');matches=[i for i,q in enumerate(plan.spans)if q.raw.decode().strip().casefold()==pre]
    at=matches[int(occ)]if occ else matches[0];assert occ or len(matches)==1
    if pre in (('warm','cold')if axis==0 else ('dry','wet')):
     statuses.append(O);evidence.append(dict(role=role,status='observed_canonical',span=at,canonical=pre));continue
    status,canonical=mem.resolve(('material',role,pre),expected=mem.sha)
    statuses.append(O if status=='observed'else A);evidence.append(dict(role=role,status=status,span=at,canonical=canonical))
    if canonical:
     raw=plan.spans[at].raw.decode();left=raw[:len(raw)-len(raw.lstrip())];right=raw[len(raw.rstrip()):];replacements[at]=tuple(enc(left+canonical+right))
   active['status']=tuple(statuses);active['msha']=mem.sha;active['m_evidence']=evidence;active['alias_changed']=bool(replacements)
   ids=[tid for i,q in enumerate(plan.spans)for tid in (replacements.get(i,q.ids))]
  v=arr(torch.nn.functional.normalize(torch.stack([core.get_vec64(i)for i in ids]).sum(0),dim=0));return np.clip((v-mu)@theta,-1.,1.)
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
   r0=residual(active['text']);z=coordinate(active['text']);use=np.array([x==O for x in active['status']]);v=np.where(use,z,0.);cdrive=np.where(use,(D@v)[:2],0.);cdrive/=max(1.,float(np.max(np.abs(cdrive)))/.15)
   if mphase is not None and active.get('alias_changed') and use.all():
    bal=(D@np.sign(v))[:2];bal*=float(np.linalg.norm(cdrive))/max(float(np.linalg.norm(bal)),1e-12);cdrive=bal/max(1.,float(np.max(np.abs(bal)))/.15)
   valid=bool(use.all());present=valid
   drive=np.array([*cdrive,.40 if present else 0.]);offset=np.zeros(128,dtype=np.float32);offset[cells]=np.array([*np.where(use,fixed[:2],0.),fixed[2]if present else 0.])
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
    f=frames[0];bits=[int(f.spikes_by_zone[1,0,int(c)]>0)for c in cells];present=bool(bits[2]) and bool(torch.count_nonzero(f.mesh_final_source==1))
    if present:
     a,b=[2*bits[i]-1 for i in range(2)];v=np.array([1.,a,b,a*b],dtype=np.float32)/2.;sw=np.array([1.,b,a,a*b],dtype=np.float32)/2.
     real=arr(loop.decoder_input(loop.last_features))
     if basis is None:basis=np.linalg.qr(rng.normal(size=(len(real),4)))[0].astype(np.float32)
     z=real@basis;z=z/max(np.linalg.norm(z),1e-12);trace=(v,sw,z,tuple(bits))
  if not event or trace is None:
   if mode!='capture':local_calls.append(dict(pos=current_pos,adapter_active=False,base_sha=h(arr(score)),new_sha=h(arr(score)),real_event=event))
   return score
  v,sw,z,bits=trace;phase=0 if current_pos==0 else 1
  def feature(vec0):
   f=np.zeros(8,dtype=np.float32);f[4*phase:4*phase+4]=vec0;return f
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
 fit=[(t,('red','blue','green','yellow')[int(l[0])*2+int(l[1])])for t,l in zip(FIT,FIT_LABELS)];held=[(t,('red','blue','green','yellow')[int(l[0])*2+int(l[1])])for t,l in zip(HELD,HELD_LABELS)]
 try:
  for text,target in fit:
   prepare(text,(O,O));target_ids=core.encode_text(target)+[core.eos_token_id];r=core.teacher_forced_likelihood(text,target,native_trace_diagnostics=True);actual_total+=r.get('measured_physical_ticks',0);active=None
  counts={p:sum(r['pos']==p for r in capture)for p in (0,1)};print('capture actual eligible',counts,flush=True);assert counts[0]>=6
  # Full-vocabulary residual CE on actual source-gated physical features and base native scores; no held tuning.
  B=torch.as_tensor(np.stack([r['base']for r in capture]),dtype=torch.float32);Y=torch.tensor([r['target']for r in capture]);training={}
  for k in ('structured','dense'):
   X=torch.as_tensor(np.stack([r[k]for r in capture]),dtype=torch.float32);W=torch.zeros((8,50257),requires_grad=True);opt=torch.optim.SGD([W],lr=.5,weight_decay=.001)
   for i in range(160):
    opt.zero_grad();loss=torch.nn.functional.cross_entropy(B+X@W,Y);loss.backward();opt.step()
    with torch.no_grad():W.mul_(min(1.,24./max(float(W.norm()),1e-12)))
   weights[k]=W.detach();training[k]=dict(loss=float(loss),accuracy=int(((B+X@W).argmax(1)==Y).sum()),norm=float(W.norm()),pin=h(arr(W)))
  assert training['structured']['pin']==bank['training']['structured']['pin'] and training['dense']['pin']==bank['training']['dense']['pin'],(training,bank['training'])
  cases0=[
  ('affected','Temperature is low, moisture is high.',('low','high'),(1,1)),
  ('affected','Temperature is low, moisture is low.',('low#0','low#1'),(1,0)),
  ('affected','Moisture is high, temperature is low.',('low','high'),(1,1)),
  ('affected','The sample shows low temperature and low moisture.',('low#0','low#1'),(1,0)),
  ('protected','Temperature is high, moisture is low.',('high','low'),(0,0)),
  ('protected','Moisture is high, temperature is high.',('high#1','high#0'),(0,1)),
  ('protected','The material is cold and wet.',('cold','wet'),(1,1)),
  ('protected','The material is warm and dry.',('warm','dry'),(0,0))]
  results={}
  for mode0 in ('structured','swap'):
   mode=mode0;rows=[]
   for mphase in ('before','acquired','revision','reversal'):
    cases=[]
    for group,text,words,label in cases0:
     lab=list(label)
     if mphase=='revision'and group=='affected':lab[0]=0
     target=('red','blue','green','yellow')[lab[0]*2+lab[1]]if mphase!='before' or all(w.split('#')[0]in ('warm','cold','dry','wet')for w in words)else None
     cases.append((group,text,target,(O,O),dict(scope='material',words=words)))
    cases += [('old',t,y,None,None)for t,y in OLD+OLD_HELD]
    cases += [('unknown','The material contains an unclassified reading.',None,(A,A),dict(scope='unknown',words=())),('unknown','If the temperature is low, what about the material?',None,(H,A),dict(scope='unknown',words=()))]
    for group,text,target,status,case in cases:
     prepare(text,status);current_case=case;target_ids=[];base_calls=len(local_calls);start=int(core.chemistry.tick)
     with core.evaluation_context():out=core.pure_neural_generate_response(text,max_tokens=2,use_ngrams=False,beam_width=1,branch_factor=1,release_adaptation=False);actual_total+=int(core.chemistry.tick)-start
     ids=out.get('selected_surface_token_ids',[]);eos=bool(out.get('stopped_by_learned_eos'));exp=core.encode_text(target)if target else None
     rows.append(dict(phase=mphase,group=group,source=sha256(text.encode()).hexdigest(),target=exp,actual=ids,eos=eos,correct=ids==exp and eos if exp is not None else False,finish=out.get('generation_finish_reason'),local_calls=local_calls[base_calls:],evidence=active.get('m_evidence')if active else None,coordinate=active.get('coordinate')if active else None,status=active.get('status')if active else None))
     active=None;current_case=None;print(mode,mphase,group,ids,eos,flush=True)
   phases={p:[r for r in rows if r['phase']==p]for p in memories};rev={r['source']:r for r in phases['revision']};back={r['source']:r for r in phases['reversal']}
   affected=[r for r in phases['acquired']if r['group']=='affected'];protected=[r for r in phases['acquired']if r['group']in ('protected','old')]
   key=lambda r:digest([r['actual'],r['eos'],r['local_calls']])
   results[mode]=dict(rows=rows,phases={p:{g:sum(x['correct']for x in a if x['group']==g)for g in ('affected','protected','old')}for p,a in phases.items()},flips=sum(r['correct'] and rev[r['source']]['correct']and back[r['source']]['correct']and r['actual']!=rev[r['source']]['actual'] and r['actual']==back[r['source']]['actual']for r in affected),protected_exact=sum(key(r)==key(rev[r['source']])==key(back[r['source']])for r in protected),protected_count=len(protected),unknown_adapter=sum(any(y['adapter_active']for y in r['local_calls'])for r in rows if r['group']=='unknown'),unsupported=sum(bool(r['actual'])for r in rows if r['group']=='unknown'))
 finally:active=None;colcls.step=step0;USNeuronPool.step=neuron0;cls._language_token_distribution=dist0;loopcls.predict=predict0;restore()
 assert data_sha256(core.spiking_language_loop.w_projector)==w0 and data_sha256((core.vsa_encoder.w_proj,core.vsa_encoder.base_active_bins,core.vsa_encoder.hashed_sdr.micro_weights))==op
 return dict(pin=pin,physical_ticks=actual_total,frozen_w=w0,capture_counts=counts,training=training,bank_receipt_sha=sha256(bank_receipt.read_bytes()).hexdigest(),memory=mpins,results=results)
def main():
 import torch,ziwago
 from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
 p=argparse.ArgumentParser();p.add_argument('--presence-receipt',type=Path,required=True);p.add_argument('--bank-receipt',type=Path,required=True);p.add_argument('--assets',type=Path,required=True);p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--source-plan',type=Path,required=True);p.add_argument('--receiver',type=Path,required=True);p.add_argument('--capacity',type=Path,required=True);p.add_argument('--seed',type=int,required=True);p.add_argument('--candidate-root',type=Path,required=True);p.add_argument('--arm',choices=ARMS,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();runtime=runtime_package_sha256(a.candidate_root);assert runtime==('537a586ebdb5c15086690c983209b98ac1017f3908178c6932cf8293003a043f',233);assert Path(ziwago.__file__).resolve().parents[1]==a.candidate_root.resolve()
 for f,h0 in ASSETS.items():assert sha256((a.assets/'data/gpt2'/f).read_bytes()).hexdigest()==h0
 seed=a.seed;torch.set_num_threads(1);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);core=Flat(a.assets,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
 try:r=run(core,torch,a.checkpoint,a.source_plan,a.receiver,a.capacity,seed,a.arm,a.presence_receipt,a.bank_receipt);a.out.write_text(json.dumps(dict(scope='P328_m_revision_new_microbank',runtime=runtime,assets=ASSETS,result=r),indent=2,sort_keys=True,allow_nan=False)+'\n')
 finally:core.close()
if __name__=='__main__':main()
