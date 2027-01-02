"""Actual native conditional-context learning, same BPE prompt different ACh context."""
import argparse,dataclasses,functools,json,random,hashlib
from pathlib import Path
import numpy as np
import torch
from torch.nn.functional import normalize
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat,ExternalEvaluationBackupCache
from ziwago.organism.trainer_handoff import data_sha256 as sha,runtime_source_sha256
from ziwago.cognition.language import query_preparation as qp
from ziwago.cognition.language.parts.readout_math import ReadoutMath
from ziwago.app.data import TokenizedDialogPair
from tools.probes.native_full_vocab_retention import Case,free,check_vocab,digest
p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--seed',type=int,choices=(2273,2281),required=True);p.add_argument('--arm',choices=('color','constant','context'),required=True);a=p.parse_args()
def mix_code(key,j):
 return int.from_bytes(hashlib.blake2b(str(key).encode('ascii')+bytes([j]),digest_size=8,person=b'CA3-address-v1').digest(),'little')%2048
address_scope=None;address_state=None;address_log=[];imprints=[];imprint_address_call=0;cross_mode='context'
def address(token_ids,normalize=True):
 global imprint_address_call
 # Both ablations reserve identical 3*number_of_unique_ids bits for normal short clauses.
 # First bit identity, other two either identity (sham) or observed adjacent content-token relations.
 seq=list(map(int,token_ids));unique={}
 for i,t in enumerate(seq):
  if t not in unique:
   unique[t]=(seq[i-1] if i>0 else -1,seq[i+1] if i+1<len(seq) else -2)
 out=torch.zeros(2048,dtype=torch.float32);used=set()
 tag=None
 # Context applies only to actual cue addresses, never to the response address.
 if address_scope=='retrieve' or (address_scope=='imprint' and imprint_address_call==0):
  assert address_state in (-1,1)
  tag=address_state if cross_mode=='context'else -address_state if cross_mode=='reverse'else 0 if cross_mode=='constant'else None
 if address_scope=='imprint':imprint_address_call+=1
 # Deterministic collision resolution independent of sequence order beyond actual neighbor keys.
 for t in sorted(unique):
  prev,nxt=unique[t]
  keys=(t,(t,prev),(t,nxt) if tag is None else (t,nxt,tag))
  for j,key in enumerate(keys):
   if len(used)==2048:break
   b=mix_code(key,j)
   while b in used:b=(b+1)%2048
   used.add(b)
 out[list(used)]=1.
 if address_scope is not None:address_log.append({'scope':address_scope,'tag':tag,'ids':list(seq),'sparsity':len(used),'sha':sha(out)})
 return torch.nn.functional.normalize(out+1e-8,p=2,dim=0) if normalize else out
ReadoutMath.compute_cortical_sdr2048=staticmethod(address)
torch.set_num_threads(1);random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed)
def emit(x):print(json.dumps(x,allow_nan=False),flush=True)
c=Flat(root=a.assets,workers=1,cpu_threads=1,seed=a.seed,cortical_shape=(4,256),speech_representation='coincidence',collect_telemetry=False)
ids=list(range(50257));l=c.spiking_language_loop;l.ensure_tokens(ids);check_vocab(c,ids)
# Four known actors, two disjoint TRAIN pairs and crossed heldout events.
# Moderate actual ACh bracket centered around default initialized .5.
names,obj0,obj1,cal_obj={
 2273:(('Harry','Susan','George','Linda'),'book','lamp','folder'),
 2281:(('Alice','Robert','Clara','Frank'),'pen','bowl','coin')}[a.seed]
pairs=(names[:2],names[2:],(names[0],names[2]),(names[1],names[3]))
levels=(.4,.6)
cases=[]
for gi,(left,right) in enumerate(pairs):
 for obj in ((obj0,obj1)if gi<2 else (obj0,)):
  for ass in (0,1):
   giver,receiver=(left,right)if ass==0 else (right,left)
   for ctx in (0,1):
    answer=(giver,receiver)[ctx];target=c.encode_text(answer);assert len(target)==1
    for form in ('active','passive'):
     split='train'if gi<2 and obj==obj0 and form=='active'else 'heldout'
     event=f'{giver} gave {receiver} a {obj}.'if form=='active'else f'{receiver} received a {obj} from {giver}.'
     prompt=event+f' Who is relevant to the {obj}?'
     pair=f'{split}-{obj}_p{gi}-{form}-{ass}'
     cases.append(Case(f'{pair}-{ctx}','A',split,form,prompt,target[0],answer,pair,ass,ctx))
cases.sort(key=lambda x:(x.split!='train',x.pair,x.role))
assert len(cases)==48 and sum(z.split=='train'for z in cases)==8 and len({tuple(c.encode_text(z.prompt))for z in cases})==24
from ziwago.cognition.language.role_alignment import fit_alignment,paired_query
from ziwago.cognition.language.query_preparation import fit_phase_map,validate_phase_map
paired_events=[];calibration_prompts=[]
for base in pairs[:2]:
 for obj in (obj0,cal_obj):
  for ass in (0,1):
   giver,receiver=base if ass==0 else base[::-1]
   active=f'{giver} gave {receiver} a {obj}.';inverse=f'{receiver} received a {obj} from {giver}.'
   paired_events.append((c.encode_text(active),c.encode_text(inverse)))
   calibration_prompts.append(active+f' Who is relevant to the {obj}?')
assert len(paired_events)==len(calibration_prompts)==8
assert not set(calibration_prompts)&{z.prompt for z in cases if z.split=='heldout'}
alignment=fit_alignment(paired_events);phase=fit_phase_map(c,calibration_prompts)
c.voice_phase_map=validate_phase_map(dict(phase,alignment=alignment));assert all(paired_query(q,c.voice_phase_map)==p for p,q in paired_events)
source_frame_reference=tuple(alignment['reference']);source_frame_length=len(source_frame_reference);slots=[i for i,t in enumerate(source_frame_reference)if t is None]
changed=[]
for gi in (0,1):
 rr=sorted([z for z in cases if z.split=='train'and z.pair.split('-')[1].endswith(f'p{gi}')and z.role==0],key=lambda z:z.assignment)
 assert len(rr)==2
 x,y=[c.encode_text(z.prompt)for z in rr];changed.append({i for i in slots if x[i]!=y[i]})
actors=sorted(set.intersection(*changed));assert len(actors)==2 and len(slots)==3
source_fit={'actor_sites':actors,'variable_sites':slots,'alignment':alignment,'calibration_events':paired_events,'phase_sha':sha(c.voice_phase_map),'source_calibration_ids':[c.encode_text(z)for z in calibration_prompts]}
# Only actual chemistry value drives modulation; intervention schedule does not
# enter the cue except by setting the actual state before each query prep.
active_level=None;mods=[];preps=[]
native_prepare=c._prepare_language_query
@functools.wraps(native_prepare)
def prepare(prompt,q,*args,**kw):
 global address_scope,address_state
 assert active_level is not None
 c.chemistry.s.ach=float(active_level)
 before=int(c.chemistry.tick)
 kw['query_preparation_mode']='paired'
 prior=(address_scope,address_state);start=len(address_log);actual=float(c.chemistry.s.ach);sign=-1 if actual<.5 else 1;assert actual in levels
 address_scope,address_state='retrieve',sign
 try:out=native_prepare(prompt,q,*args,**kw)
 finally:address_scope,address_state=prior
 preps.append({'actual_ach_at_prep':active_level,'after_ach':float(c.chemistry.s.ach),'raw_sha':sha(q),'chosen_sha':sha(out[0]),'poles':[sha(v)for v in out[1]],'clock_before':before,'clock_after':int(c.chemistry.tick),'address_calls':address_log[start:],'selected_pole_indices':list(c.last_selected_ca3_pole_indices)})
 return out
c._prepare_language_query=prepare
from ziwago.cognition.language.parts.banks import ReadoutBanks
original_imprint=ReadoutBanks._imprint_ca3_pole
@functools.wraps(original_imprint)
def imprint(readout,query,stimulus_ids,response_content_ids,f_mod):
 global address_scope,address_state,imprint_address_call
 assert preps and len({z['actual_ach_at_prep']for z in preps})==1
 actual=preps[-1]['actual_ach_at_prep'];sign=-1 if actual<.5 else 1
 prior=(address_scope,address_state,imprint_address_call);address_scope,address_state,imprint_address_call='imprint',sign,0
 n0=int(readout.w_ca3_attractors.shape[0]);start=len(address_log)
 try:
  # Exactly the existing acquisition/merge rule; only caller-qualified cue SDR differs.
  idx=original_imprint(readout,query,stimulus_ids,response_content_ids,f_mod)
  assert imprint_address_call==2
 finally:address_scope,address_state,imprint_address_call=prior
 ar=address_log[start:];assert len(ar)==2 and ar[0]['ids']==list(stimulus_ids) and ar[1]['ids']==list(response_content_ids) and ar[1]['tag'] is None
 imprints.append({'state':actual,'cue':ar[0],'response_address':ar[1],'query_sha':sha(query),'row':idx,'rows_before':n0,'rows_after':int(readout.w_ca3_attractors.shape[0]),'sdr_row_sha':sha(readout.w_ca3_sdr[idx])})
 return idx
ReadoutBanks._imprint_ca3_pole=staticmethod(imprint)
original_residual=qp.prepare_ordered_residual_input
@functools.wraps(original_residual)
def colored(core,prompt,native,**kw):
 raw,r=original_residual(core,prompt,native,**kw)
 ach=float(core.chemistry.s.ach)
 q=max(-.5,min(.5,.5*(ach-.5)/.1))
 q=q # all arms use identical true-state source cue; address is sole experimental factor
 ids0=r['sensory_ids'];supported=len(ids0)>source_frame_length and all(t is None or t==ids0[i]for i,t in enumerate(source_frame_reference))
 if supported:
  vs=[normalize(core.get_vec64(ids0[i]).to(raw),dim=0)for i in slots]
  content=normalize(torch.stack(vs).sum(0),dim=0)
  left,right=[normalize(core.get_vec64(ids0[i]).to(raw),dim=0)for i in actors]
  supported=bool((left-right).norm()>1e-6 and content.norm()>1e-6)
 if supported:
  relational=normalize(content+q*normalize(left-right,dim=0),dim=0);new=normalize(raw+.5*relational,dim=0)
 else:new=raw
 r['ordered_input']=new.detach().cpu().numpy().copy()
 mods.append({'ach':ach,'beta':q,'raw_sha':sha(raw),'new_sha':sha(new),'input_ids':r['prompt_ids'],'identity_supported':supported,'source_identity':[ids0[i]for i in actors]if supported else None})
 return new,r
qp.prepare_ordered_residual_input=colored
original_generate=c.pure_neural_generate_response
@functools.wraps(original_generate)
def generate(*args,**kw):
 kw['query_preparation_mode']='paired';return original_generate(*args,**kw)
c.pure_neural_generate_response=generate
def owner():
 r=c.dendritic_plateau_readout
 return {'digest':digest(c),'clock':int(c.chemistry.tick),'W':sha(l.w_projector),'bank':sha((r.w_ca3_attractors,r.w_ca3_sdr,r.w_ca3_salience,r.sdr_column_usage)),'ach':float(c.chemistry.s.ach)}
train_reads=[];code_ids=sorted({c.encode_text(w)[0]for w in names})+[c.eos_token_id];assert len(set(code_ids))==5 and all(len(c.encode_text(w))==1 for w in names)
def evaluate(label,items=None):
 global active_level,l
 panel_owner=owner();items=cases if items is None else items;panel_rows=[]
 for ctx in (0,1):
  pin=owner();snapshot=c.export_runtime_state();rng=(random.getstate(),np.random.get_state(),torch.get_rng_state())
  active_level=levels[ctx];c.chemistry.s.ach=active_level;installed=owner()
  try:
   with ExternalEvaluationBackupCache() as cache:
    for case in [z for z in items if z.role==ctx]:
     assert owner()==installed
     preps.clear();mods.clear();address_log.clear()
     observed=[];old=c._language_token_distribution;had='_language_token_distribution'in vars(c);old_attr=vars(c).get('_language_token_distribution')
     @functools.wraps(old)
     def observe(q,prefix,pos,*args,**kw):
      out=old(q,prefix,pos,*args,**kw);tokens,score,f0,_=out
      if int(pos)==0:
       assert tokens==ids and mods and mods[0]['identity_supported']
       actors=mods[0]['source_identity'];read=l.decoder_input(l.last_features).detach();W=l.w_projector;idx=[l.token_to_col[t]for t in actors];actual=score[idx].detach();dot=(read.to(W)@W[:,idx]).to(actual);event=bool(l.last_spike_nonzero)
       observed.append({'eventful':event,'actor_ids':actors,'actor_scores':actual.tolist()if event else None,'read':read.cpu().flatten().tolist()if event else None,'read_sha':sha(read)if event else None,'dot_error':float((dot-actual).abs().max()),'first_winner':int(tokens[int(score.argmax())])if event else None,'eos':float(score[l.token_to_col[c.eos_token_id]])if event else None})
       if label in ('after_training','extra_before')and case.split=='train':
        ci=[l.token_to_col[t]for t in code_ids];others=score.detach().clone();others[ci]=-torch.inf;pred=(read.to(W)@W).to(score);observed[-1].update(known_ids=code_ids,known_scores=score[ci].tolist()if event else None,max_other=float(others.max())if event else None,full_dot_error=float((pred-score).abs().max()),target=case.target,case=case.key)
      return out
     c._language_token_distribution=observe
     try:r=free(c,case,ids,cache,recovery=1,release=True,max_tokens=3)
     finally:
      if had:setattr(c,'_language_token_distribution',old_attr)
      else:delattr(c,'_language_token_distribution')
     assert len(observed)==1
     assert owner()==installed
     rec={'stage':'free','label':label,'ctx':ctx,'case':case.key,'row':r,'mods':list(mods),'preps':list(preps),'first_read':observed[0],'cross_mode':cross_mode};panel_rows.append(rec);emit(rec)
     if label in ('after_training','extra_before')and case.split=='train':train_reads.append(observed[0])
  finally:
   c.load_runtime_state(snapshot,remove_missing_attributes=True);l=c.spiking_language_loop
   random.setstate(rng[0]);np.random.set_state(rng[1]);torch.set_rng_state(rng[2]);active_level=None
  assert owner()==pin;emit({'stage':'state_restore','label':label,'ctx':ctx,'exact':True,'owner':pin})
 assert owner()==panel_owner;return panel_rows
try:
 emit({'stage':'start','runtime':runtime_source_sha256(),'torch':torch.__version__,'seed':a.seed,'arm':a.arm,'cases':[dataclasses.asdict(z)|{'ids':c.encode_text(z.prompt)}for z in cases],'owner':owner(),'levels':levels,'source_fit':source_fit})
 # Historical Stage55 full initial panel exactly restores owner and RNG. Omit to avoid duplicated work.
 import gzip
 hpath=Path(__file__).parent.parent/'architecture-ach-role-context'/f'{a.seed}-color-results'/f'{a.seed}-color-main.jsonl.gz'
 hist=list(map(json.loads,gzip.open(hpath,'rt')));assert a.arm=='context' and owner()==hist[0]['owner'];emit({'stage':'initial_gate','exact':True,'historical_stage55':True})
 # Counterbalanced fixed order, equal native exposure, mirrored within each wave.
 for wave,ctx in enumerate((0,1,1,0,1,0,0,1),start=1):
  active_level=levels[ctx];c.chemistry.s.ach=active_level
  base=[z for z in cases if z.split=='train'and z.role==ctx];assert len(base)==4
  schedule=[]
  for j in range(3):
   seq=base if (j+wave)%2==0 else base[::-1]
   schedule.extend(seq)
  pairs=[TokenizedDialogPair('ask_to_test_ach_context',c.encode_text(z.prompt),[z.target],1.,split='train')for z in schedule]
  before=owner();preps.clear();mods.clear();address_log.clear();imprints.clear();credit=[]
  original_learn=l.learn
  @functools.wraps(original_learn)
  def learn(out,target,*args,**kw):
   res=original_learn(out,target,*args,**kw);credit.append({'target':int(target),'updated':bool(res.get('updated')),'frames':[int(f.tick_id)for f in out.zone_event_frames]});return res
  l.learn=learn;c.life.cfg.language_full_window=True
  try:r=c.train_wave_with_neuromodulator_reward(pairs,wave_idx=wave,training_modules=('spiking','dendritic','hippocampus'),query_preparation_mode='paired',mesh_recovery_extra_windows=0)
  finally:delattr(l,'learn');c.life.cfg.language_full_window=False
  after=owner();emit({'stage':'train','wave':wave,'ctx':ctx,'schedule':[z.key for z in schedule],'ticks':after['clock']-before['clock'],'before':before,'after':after,'credits':credit,'updates':r.get('spiking_token_updates'),'mods':list(mods),'preps':list(preps),'imprints':list(imprints),'pole_rows':int(c.dendritic_plateau_readout.w_ca3_attractors.shape[0])})
  check_vocab(c,ids);active_level=None

 panel=[z for z in cases if z.split=='train' or z.pair.split('-')[1].endswith(('_p2','_p3'))];assert len(panel)==24
 baseline=evaluate('after_training',panel);import gzip
 root=Path(__file__).parent.parent/'architecture-ach-role-context-address';history=list(map(json.loads,gzip.open(root/f'{a.seed}-context-results'/f'{a.seed}-context-main.jsonl.gz','rt')));prior={z['case']:z for z in history if z['stage']=='free'};fields=('decision_ids','full_rank','physical_ticks','exact_eos','finish_reason')
 raw=sum(all(x['row'][k]==prior[x['case']]['row'][k] for k in fields)for x in baseline)
 hist_gate={'raw_exact':raw,'n':24,'W_exact':owner()['W']==history[-1]['owner']['W'],'bank_exact':owner()['bank']==history[-1]['owner']['bank'],'clock_exact':owner()['clock']==history[-1]['owner']['clock']};emit({'stage':'historical_gate',**hist_gate});assert raw==24 and all(hist_gate[k]for k in ('W_exact','bank_exact','clock_exact'))
 orig_train=[z for z in cases if z.split=='train'];assert len(orig_train)==8
 # cal_obj was used for source-only phase calibration, never in original output training or heldout.
 extra_cases=[dataclasses.replace(z,key='extra-'+z.key,pair='extra-'+z.pair,prompt=z.prompt.replace(obj0,cal_obj))for z in orig_train]
 assert len(extra_cases)==8 and not {z.prompt for z in extra_cases}&{z.prompt for z in cases}
 emit({'stage':'source_augmentation','cases':[dataclasses.asdict(z)|{'ids':c.encode_text(z.prompt)}for z in extra_cases],'source_calibration_object':cal_obj,'no_crossed_pairs':True})
 evaluate('extra_before',extra_cases)
 train_items=orig_train+extra_cases
 stops=[];pin=owner()
 for ctx in (0,1):
  snap=c.export_runtime_state();rng=(random.getstate(),np.random.get_state(),torch.get_rng_state());active_level=levels[ctx];c.chemistry.s.ach=active_level;installed=owner()
  try:
   for case in [z for z in train_items if z.role==ctx]:
    original=c._language_token_distribution;had='_language_token_distribution'in vars(c);old=vars(c).get('_language_token_distribution');observed=[]
    @functools.wraps(original)
    def capture(q,prefix,pos,*args,**kw):
     out=original(q,prefix,pos,*args,**kw)
     if int(pos)==1:
      tokens,score,f0,_=out;assert tokens==ids and list(prefix)==[case.target];read=l.decoder_input(l.last_features).detach();W=l.w_projector;pred=(read.to(W)@W).to(score);event=bool(l.last_spike_nonzero);ixs=[l.token_to_col[t]for t in code_ids];others=score.detach().clone();others[ixs]=-torch.inf;observed.append({'case':case.key,'target':c.eos_token_id,'known_ids':code_ids,'known_scores':[float(score[i])for i in ixs],'max_other_score':float(others.max()),'eventful':event,'feature':read.cpu().flatten().tolist(),'feature_sha':sha(read),'dot_error':float((pred-score).abs().max()),'winner':int(tokens[int(score.argmax())])if event else None})
     return out
    c._language_token_distribution=capture
    try:ret=c.teacher_forced_likelihood(case.prompt,case.color,native_trace_diagnostics=True)
    finally:
     if had:setattr(c,'_language_token_distribution',old)
     else:delattr(c,'_language_token_distribution')
    assert owner()==installed;emit({'stage':'teacher_stop','case':case.key,'ctx':ctx,'rows':observed,'physical_ticks':ret.get('measured_physical_ticks',0),'exact_owner':True});stops.extend(observed)
  finally:
   c.load_runtime_state(snap,remove_missing_attributes=True);l=c.spiking_language_loop;random.setstate(rng[0]);np.random.set_state(rng[1]);torch.set_rng_state(rng[2]);active_level=None
  assert owner()==pin;emit({'stage':'teacher_context_restore','ctx':ctx,'exact':True})

 qualified=len(train_reads)==len(stops)==16 and all(x['eventful']and x['full_dot_error']<1e-5 for x in train_reads) and all(x['eventful']and x['dot_error']<1e-5 for x in stops)
 if not qualified:emit({'stage':'fit_gate','qualified':False,'reason':'missing_native_train_or_STOP'})
 else:
  import importlib.util
  spec=importlib.util.spec_from_file_location('lane1_role_dual_margin',Path(__file__).with_name('train_only_inequality.py'));solver=importlib.util.module_from_spec(spec);spec.loader.exec_module(solver)
  col_indices=[l.token_to_col[t]for t in code_ids];idx=torch.tensor(col_indices,dtype=torch.long,device=l.w_projector.device);oldW=l.w_projector.index_select(1,idx).detach().clone();caps=.75*oldW.double().norm(dim=0)
  first=[{'case':z['case'],'target':z['target'],'known_ids':code_ids,'known_scores':z['known_scores'],'max_other_score':z['max_other'],'feature':z['read']}for z in train_reads]
  samples=first+[{**z,'case':z['case']+'-STOP'}for z in stops];C=torch.tensor([z['feature']for z in samples],dtype=torch.float64)
  trials={};chosen_floor=None;delta=None
  for floor in (.20,.10):
   candidate,gate=solver.solve(samples,[],caps.tolist(),margin=floor);trials[str(floor)]=gate
   if gate['bounded']['qualified']:
    chosen_floor=floor;delta=torch.tensor(candidate,dtype=torch.float64);break
  emit({'stage':'fit_gate','qualified':True,'margin_trials':trials,'chosen_floor':chosen_floor,'teacher_STOP_correct':sum(z['winner']==c.eos_token_id for z in stops)})
  if delta is not None:
   choices=[('dual_margin',delta)]
   gen=torch.Generator().manual_seed(93821);_,sv,V=torch.linalg.svd(C,full_matrices=False);rk=int((sv>max(C.shape)*torch.finfo(sv.dtype).eps*sv.max()).sum());Q=V[:rk];sh=[]
   for ix in range(len(code_ids)):
    v=torch.randn(C.shape[1],dtype=torch.float64,generator=gen);v=v-Q.T@(Q@v);sh.append(v/max(float(v.norm()),1e-12)*float(delta[:,ix].norm()))
   choices.append(('norm_sham',torch.stack(sh,dim=1)))
   noW=digest(c,omit_W=True);mask=[j for j in range(l.w_projector.shape[1])if j not in set(col_indices)];otherW=sha(l.w_projector[:,mask])
   panel=[z for z in cases if z.split=='train' or z.pair.split('-')[1].endswith(('_p2','_p3'))];assert len(panel)==24
   for mode,dd in choices:
    newW=oldW+dd.to(oldW);actual=(newW-oldW).double();scores=C@actual;margins=[]
    for ii,z in enumerate(samples):
     k=code_ids.index(z['target']);ss=torch.tensor(z['known_scores'],dtype=torch.float64)+scores[ii];margins.append(float(ss[k])-max(z['max_other_score'],max(float(ss[j])for j in range(len(code_ids))if j!=k)))
    if mode=='dual_margin':assert min(margins)>=chosen_floor-1e-5 and bool((actual.norm(dim=0)<=caps+1e-6).all())
    emit({'stage':'fit','mode':mode,'actual_norms':actual.norm(dim=0).tolist(),'actual_continue_margins':margins[:16],'actual_STOP_margins':margins[16:],'delta_sha':sha(actual)})
    try:
     with torch.no_grad():l.w_projector.index_copy_(1,idx,newW)
     assert digest(c,omit_W=True)==noW and sha(l.w_projector[:,mask])==otherW
     evaluate('fit_'+mode,panel+extra_cases)
     # Actual teacher STOP retest under the same real ACh context.
     fit_owner=owner()
     for ctx in (0,1):
      snap=c.export_runtime_state();rng=(random.getstate(),np.random.get_state(),torch.get_rng_state());active_level=levels[ctx];c.chemistry.s.ach=active_level;installed=owner()
      try:
       for case in [z for z in cases if z.split=='train'and z.role==ctx]:
        original=c._language_token_distribution;had='_language_token_distribution'in vars(c);old_attr=vars(c).get('_language_token_distribution');observed=[]
        @functools.wraps(original)
        def capture_after(q,prefix,pos,*args,**kw):
         out=original(q,prefix,pos,*args,**kw)
         if int(pos)==1:
          tokens,score,f0,_=out;assert tokens==ids and list(prefix)==[case.target];read=l.decoder_input(l.last_features).detach();W=l.w_projector;predscore=(read.to(W)@W).to(score);event=bool(l.last_spike_nonzero);e=l.token_to_col[c.eos_token_id];other=score.detach().clone();other[e]=-torch.inf;observed.append({'eventful':event,'feature_sha':sha(read),'dot_error':float((predscore-score).abs().max()),'winner':int(tokens[int(score.argmax())])if event else None,'EOS_margin':float(score[e]-other.max())if event else None})
         return out
        c._language_token_distribution=capture_after
        try:ret=c.teacher_forced_likelihood(case.prompt,case.color,native_trace_diagnostics=True)
        finally:
         if had:setattr(c,'_language_token_distribution',old_attr)
         else:delattr(c,'_language_token_distribution')
        assert owner()==installed;emit({'stage':'teacher_stop_after','mode':mode,'case':case.key,'ctx':ctx,'rows':observed,'physical_ticks':ret.get('measured_physical_ticks',0),'exact_owner':True})
      finally:
       c.load_runtime_state(snap,remove_missing_attributes=True);l=c.spiking_language_loop;random.setstate(rng[0]);np.random.set_state(rng[1]);torch.set_rng_state(rng[2]);active_level=None
      assert owner()==fit_owner;emit({'stage':'teacher_context_restore_after','mode':mode,'ctx':ctx,'exact':True})
    finally:
     with torch.no_grad():l.w_projector.index_copy_(1,idx,oldW)
    assert owner()==pin;emit({'stage':'W_restore','mode':mode,'exact':True})
 emit({'stage':'summary','status':'complete','owner':owner(),'pole_rows':int(c.dendritic_plateau_readout.w_ca3_attractors.shape[0])})

finally:c.close()
