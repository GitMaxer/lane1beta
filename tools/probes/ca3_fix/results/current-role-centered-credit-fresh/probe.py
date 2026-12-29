"""Fresh role/order source coverage and actual selected clause-phase provenance."""
import argparse,dataclasses,functools,json,random,sys,subprocess
from pathlib import Path
import numpy as np,torch
from torch.nn.functional import normalize
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat,ExternalEvaluationBackupCache
from ziwago.organism.trainer_handoff import data_sha256 as sha,runtime_source_sha256
from ziwago.app.data import TokenizedDialogPair
from tools.probes.native_full_vocab_retention import Case,free,check_vocab,digest
p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--arm',choices=('phase',),required=True);p.add_argument('--seed',type=int,choices=(2453,),default=2453);a=p.parse_args()
torch.set_num_threads(1);random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed)
def emit(x):print(json.dumps(x,allow_nan=False),flush=True)
c=Flat(root=a.assets,workers=1,cpu_threads=1,seed=a.seed,cortical_shape=(4,256),speech_representation='coincidence',collect_telemetry=False)
ids=list(range(50257));l=c.spiking_language_loop;l.ensure_tokens(ids);check_vocab(c,ids)
names=('Nora','Paul');objs=('ring','book');codes=('orange','blue')
cases=[];metadata={}
def add(key,prompt,recipient,split,kind,assignment,query,view,order,pair):
 answer=codes[names.index(recipient)];target=c.encode_text(answer);assert len(target)==1
 cases.append(Case(key,'A',split,kind,prompt,target[0],answer,pair,assignment,query))
 metadata[key]={'kind':kind,'assignment':assignment,'query':query,'view':view,'order':order,'recipient':recipient}
def event(obj,assignment):
 lhs,rhs=names if assignment==0 else names[::-1]
 return f'{lhs} handed {rhs} the {obj}',rhs
# Clause-local exposures before composite training: genuine public lesson, not injected attractor.
for i,obj in enumerate(objs):
 for ass in (0,1):
  ev,rec=event(obj,ass);add(f'clause-{i}-{ass}',ev,rec,'train','clause',ass,i,0,0,f'clause-{i}')
for view in (0,1):
 for order in (0,1):
  for query,obj in enumerate(objs):
   for ass in (0,1):
    e0,r0=event(objs[0],ass);e1,r1=event(objs[1],1-ass)
    evs=(e0,e1) if order==0 else (e1,e0)
    question=f'Who received the {obj}?' if view==0 else f'Who was the receiver of the {obj}?'
    split='train' if view==0 and order==0 else 'heldout'
    add(f'joint-{view}-{order}-{query}-{ass}',f'{evs[0]} and {evs[1]}. {question}',(r0,r1)[query],split,'joint',ass,query,view,order,f'joint-{view}-{order}-{query}')
assert len(cases)==20 and len([z for z in cases if z.split=='train'])==8
code_ids={z.target for z in cases};assert len(code_ids)==2 and all(not code_ids.intersection(c.encode_text(z.prompt)) for z in cases)
code_cols=sorted(code_ids)+[c.eos_token_id];assert code_cols[-1]==50256
ro=c.dendritic_plateau_readout
original_cleanup=ro.clean_up_stimulus_in_ca3_attractor
original_telemetry=c._record_pole_telemetry_from_vectors
original_select=c.compute_clause_attractor_poles
original_prepare=c._prepare_language_query
original_components=c._language_token_components
phase_calls=[];telemetry=[];preps=[];physical=[];scores_seen=[];observer_active=False;current_case=None;fit_label='baseline'
def measure(t):
 v=t.detach().cpu().contiguous()
 return {'sha':sha(v),'vector':v.flatten().tolist(),'norm':float(v.norm())}
@functools.wraps(original_cleanup)
def cleanup(q,*args,**kw):
 frame=sys._getframe(1);f=frame.f_locals
 real=(frame.f_code.co_name=='compute_clause_attractor_poles' and f.get('cl_vec') is q and 'tau_phase' in f)
 result=original_cleanup(q,*args,**kw)
 if real:
  phase_calls.append({'phase':int(f['tau_phase']),'clause':f['cl'],'ids':list(f['content_ids']),'source':q.detach().clone(),'pole_sha':sha(result[0]),'resonance':float(result[1][0][0]) if result[1] else None})
 return result
ro.clean_up_stimulus_in_ca3_attractor=cleanup
@functools.wraps(original_telemetry)
def record(poles,resonance):
 frame=sys._getframe(1);local=frame.f_locals
 if frame.f_code.co_name=='compute_clause_attractor_poles':
  chosen=local.get('chosen_with_phase',[])
  telemetry.append({'chosen':[{'phase':int(t),'score':float(s),'sha':sha(v)} for t,s,v in chosen],'actual':[sha(v) for v in poles],'resonance':list(resonance),'raw_clauses':list(local.get('raw_clauses',[]))})
 return original_telemetry(poles,resonance)
c._record_pole_telemetry_from_vectors=record
@functools.wraps(original_select)
def select(prompt,*args,**kw):
 phase_calls.clear();telemetry.clear()
 actual=original_select(prompt,*args,**kw);hashes=[sha(v) for v in actual]
 rec=telemetry[0] if len(telemetry)==1 else {'chosen':[],'actual':hashes,'raw_clauses':[],'resonance':[]}
 candidates=rec['chosen'];matches=[]
 if len(actual)==len(candidates)==2 and hashes==[x['sha'] for x in candidates] and [x['phase'] for x in candidates]==[0,1] and len(rec['raw_clauses'])==2:
  for v in candidates:
   h=[q for q in phase_calls if q['phase']==v['phase'] and q['pole_sha']==v['sha'] and q['source'].norm()>1e-8]
   if len(h)==1:matches.append(h[0])
 qualified=len(matches)==2
 new=actual;angles=[];source_map=[]
 if qualified and a.arm!='stock':
  new=[]
  for j,(pole,witness) in enumerate(zip(actual,matches)):
   source=matches[j if a.arm=='phase' else 1-j]
   # Actual clause-native transmitted vector, transformed by the observed phase.
   # The two arms have equal angular dose per pole; neither changes native selection.
   cue=normalize(torch.roll(source['source'].to(pole),shifts=17*witness['phase'],dims=0),dim=0)
   base=normalize(pole,dim=0);tangent=cue-torch.dot(base,cue)*base
   assert float(tangent.norm())>1e-7
   new.append(normalize(base+.5*normalize(tangent,dim=0),dim=0))
   angles.append(float(torch.dot(base,new[-1])));source_map.append({'selected_phase':witness['phase'],'source_phase':source['phase'],'source_sha':sha(source['source']),'tagged_sha':sha(cue)})
  assert len(new)==len(actual) and all(abs(v-1/(1.25**.5))<1e-5 for v in angles)
 preps.append({'kind':'selection','prompt':prompt,'actual_native_poles':hashes,'actual_return_poles':[sha(v) for v in new],'native_selected_ids':list(c.last_selected_ca3_pole_indices),'chosen':candidates,'raw_clauses':rec['raw_clauses'],'clauses':[dict(q,source=measure(q['source'])) for q in phase_calls],'qualified':qualified,'applied':qualified and a.arm!='stock','source_map':source_map,'angle_cos':angles})
 return new
c.compute_clause_attractor_poles=select
@functools.wraps(original_prepare)
def prepare(prompt,q,*args,**kw):
 kw['query_preparation_mode']='consistent';out=original_prepare(prompt,q,*args,**kw)
 preps.append({'kind':'prepare','prompt':prompt,'raw':sha(q),'chosen':sha(out[0]),'poles':[sha(v) for v in out[1]],'clock':int(c.chemistry.tick)})
 return out
c._prepare_language_query=prepare
@functools.wraps(original_components)
def components(q,prefix,pos,*args,**kw):
 out=original_components(q,prefix,pos,*args,**kw)
 if observer_active:
  physical.append({'pos':int(pos),'prefix':list(prefix),'actual_query':measure(q),'actual_presented':measure(out[1].presented_input),'feature':measure(l.decoder_input(l.last_features)),'eventful':bool(l.last_spike_nonzero)})
 return out
c._language_token_components=components
native_dist=c._language_token_distribution
@functools.wraps(native_dist)
def scored(q,prefix,pos,*args,**kw):
 out=native_dist(q,prefix,pos,*args,**kw)
 if observer_active:
  tokens,score,_,_=out;assert tokens==ids and score.numel()==50257
  feat=l.decoder_input(l.last_features).detach();W=l.w_projector;idx=[l.token_to_col[t]for t in code_cols]
  other=score.detach().clone();other[idx]=-torch.inf
  scores_seen.append({'case':current_case.key,'pos':int(pos),'prefix':list(prefix),'target':current_case.target if int(pos)==0 else c.eos_token_id,'known_ids':code_cols,'known_scores':[float(score[i])for i in idx],'max_other_score':float(other.max()),'eventful':bool(l.last_spike_nonzero),'feature':feat.cpu().flatten().tolist(),'feature_sha':sha(feat),'dot_error':float(((feat.to(W)@W).to(score)-score).abs().max()),'winner':int(tokens[int(score.argmax())])if l.last_spike_nonzero else None})
 return out
c._language_token_distribution=scored
og=c.pure_neural_generate_response
@functools.wraps(og)
def generate(*args,**kw):kw['query_preparation_mode']='consistent';return og(*args,**kw)
c.pure_neural_generate_response=generate
def owner():
 r=c.dendritic_plateau_readout
 return {'digest':digest(c),'clock':int(c.chemistry.tick),'W':sha(l.w_projector),'bank':sha((r.w_ca3_attractors,r.w_ca3_sdr,r.w_ca3_salience,r.sdr_column_usage))}
rows_baseline=[];stop_baseline=[];train_first=[];train_stop=[]
def panel(label):
 global observer_active,current_case
 pin=owner()
 with ExternalEvaluationBackupCache() as cache:
  for case in cases:
   assert owner()==pin;preps.clear();physical.clear();scores_seen.clear();current_case=case;observer_active=True
   try:r=free(c,case,ids,cache,recovery=1,release=True,max_tokens=3)
   finally:observer_active=False
   assert owner()==pin and len([x for x in physical if x['pos']==0])==1
   first=[x for x in scores_seen if x['pos']==0];assert len(first)==1
   z={'stage':'free','label':label,'case':case.key,'row':r,'preps':list(preps),'physical':list(physical),'actual_first':first[0]}
   if label in ('initial','after_training'):
    rows_baseline.append({k:v for k,v in z.items() if k!='actual_first'})
   if label=='after_training'and case.split=='train':train_first.append(first[0])
   emit(z)
 assert owner()==pin;emit({'stage':'restore','label':label,'exact':True})
def stop(case):
 global observer_active,current_case
 pin=owner();preps.clear();physical.clear();scores_seen.clear();current_case=case;observer_active=True
 original=c._language_token_distribution;had='_language_token_distribution'in vars(c);old=vars(c).get('_language_token_distribution');observed=[]
 @functools.wraps(original)
 def capture(q,prefix,pos,*args,**kw):
  if int(pos)==1:kw['mesh_recovery_extra_windows']=1
  out=original(q,prefix,pos,*args,**kw)
  if int(pos)==1:
   tok,score,_,_=out;assert tok==ids and list(prefix)==[case.target]
   observed.append({'eventful':bool(l.last_spike_nonzero),'winner':int(tok[int(score.argmax())]) if l.last_spike_nonzero else None,'feature_sha':sha(l.decoder_input(l.last_features))})
  return out
 c._language_token_distribution=capture
 try:r=c.teacher_forced_likelihood(case.prompt,case.color,native_trace_diagnostics=True)
 finally:
  observer_active=False
  if had:setattr(c,'_language_token_distribution',old)
  else:delattr(c,'_language_token_distribution')
 assert owner()==pin and len(observed)==1
 st=[x for x in scores_seen if x['pos']==1];assert len(st)==1 and st[0]['prefix']==[case.target]
 z={'stage':'stop','case':case.key,'rows':observed,'physical_ticks':r.get('measured_physical_ticks',0),'exact_owner':True,'preps':list(preps),'physical':list(physical)}
 if fit_label=='baseline':
  stop_baseline.append(z)
  if case.split=='train':train_stop.append(st[0])
 emit(dict(z,mode=fit_label,actual_STOP=st[0]))
train_baseline=[]
try:
 emit({'stage':'start','runtime':runtime_source_sha256(),'checkout':subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),'torch':torch.__version__,'seed':a.seed,'arm':a.arm,'cases':[dataclasses.asdict(z)|metadata[z.key]|{'ids':c.encode_text(z.prompt)} for z in cases],'owner':owner()})
 panel('initial');base=[z for z in cases if z.split=='train']
 for wave in range(1,4):
  schedule=[]
  # Stage-wise fixed sequence: each wave first teach standalone clause pairs, then full joint query pairs.
  for pool in (base[:4],base[4:]):
   for rep in range(2):
    for j in range(2):
     pair=pool[2*j:2*j+2];schedule.extend(pair[::-1] if ((wave-1)*2+rep+j)%2 else pair)
  pairs=[TokenizedDialogPair('ask_to_test_clause_phase',c.encode_text(z.prompt),[z.target],1.,split='train')for z in schedule]
  before=owner();preps.clear();credits=[];old=l.learn;c.life.cfg.language_full_window=True
  @functools.wraps(old)
  def learn(out,target,*args,**kw):
   res=old(out,target,*args,**kw);credits.append({'target':int(target),'updated':bool(res.get('updated')),'frames':[int(f.tick_id)for f in out.zone_event_frames]});return res
  l.learn=learn
  try:r=c.train_wave_with_neuromodulator_reward(pairs,wave_idx=wave,training_modules=('spiking','dendritic','hippocampus'),query_preparation_mode='consistent',mesh_recovery_extra_windows=0)
  finally:delattr(l,'learn');c.life.cfg.language_full_window=False
  after=owner();tr={'stage':'train','wave':wave,'schedule':[z.key for z in schedule],'ticks':after['clock']-before['clock'],'before':before,'after':after,'credits':credits,'updates':r.get('spiking_token_updates'),'preps':list(preps)};train_baseline.append(tr);emit(tr)
  check_vocab(c,ids)
 panel('after_training')
 for case in cases:stop(case)
 # Independent source: no historical efficacy or prior owner; fixed coverage gate.
 pin=owner()
 held=[z for z in rows_baseline if z['label']=='after_training'and next(ca.split for ca in cases if ca.key==z['case'])=='heldout']
 groups={}
 for z in held:
  case=next(ca for ca in cases if ca.key==z['case']);sel=[q for q in z['preps'] if q['kind']=='selection'];assert len(sel)==1;groups.setdefault(case.pair,[]).append(sel[0]['qualified'])
 qualified_pairs=sum(len(v)==2 and all(v) for v in groups.values())
 sample_ok=len(train_first)==len(train_stop)==8 and all(x['eventful']and x['dot_error']<1e-5 for x in train_first+train_stop) and all(z['winner']==50256 for z in train_stop)
 emit({'stage':'fresh_gate','heldout_multipole_qualified':sum(sum(v) for v in groups.values()),'heldout_both_qualified_pairs':qualified_pairs,'train_native_first_STOP_qualified':sample_ok,'coverage_qualified':qualified_pairs>=2})
 if not sample_ok or qualified_pairs<2:
  emit({'stage':'fit_gate','qualifies':False,'reason':'coverage_or_train_native_first_STOP_not_qualified','actual_train_first':train_first,'actual_train_STOP':train_stop})
  emit({'stage':'summary','status':'complete','owner':owner()})
  raise SystemExit(0)
 from solver import solve,margins,centers
 idx=torch.tensor([l.token_to_col[t] for t in code_cols],dtype=torch.long,device=l.w_projector.device);oldW=l.w_projector.index_select(1,idx).detach().clone();caps=.75*oldW[:,:2].double().norm(dim=0)
 pairs={}
 for j,z in enumerate(train_first):
  pair=next(q.pair for q in cases if q.key==z['case'])
  pairs.setdefault(pair,[]).append(j)
 D,g=solve(train_first,train_stop,caps.tolist(),pairs)
 chosen=('antisymmetric_centered_exact_STOP',D) if g['qualified'] else None
 emit({'stage':'fit_gate','qualifies':chosen is not None,'chosen':chosen[0] if chosen else None,'reports':[g],'actual_train_first':train_first,'actual_train_STOP':train_stop,'train_pairs':pairs})
 if chosen is not None:
  mode,D=chosen;delta=torch.tensor(D,dtype=torch.float64)
  C=torch.tensor([z['feature']for z in train_first+train_stop],dtype=torch.float64);S=C[8:]
  gen=torch.Generator().manual_seed(93821);_,sv,V=torch.linalg.svd(C,full_matrices=False);rk=int((sv>max(C.shape)*torch.finfo(sv.dtype).eps*sv.max()).sum());Q=V[:rk]
  # Exact common-mode-matched anti-symmetry, sampled in the physical train/STOP nullspace.
  v=torch.randn(C.shape[1],dtype=torch.float64,generator=gen);v-=Q.T@(Q@v);assert v.norm()>1e-8
  v=v/v.norm()*delta[:,1].norm()
  sham=torch.stack([-v,v,torch.zeros_like(v)],dim=1)
  other=[j for j in range(l.w_projector.shape[1])if j not in set(idx.tolist())];otherW=sha(l.w_projector[:,other]);noW=digest(c,omit_W=True)
  arm_norms=None
  for fit_label,dd in [('capacity_true',delta),('norm_sham',sham)]:
   newW=oldW+dd.to(oldW);actual=(newW-oldW).double()
   assert torch.equal(newW[:,-1],oldW[:,-1]) and int(actual[:,-1].count_nonzero())==0
   norm=actual[:,:2].norm(dim=0);fm=margins(train_first,actual.numpy());sm=margins(train_stop,actual.numpy());se=float((S@actual).abs().max())
   if fit_label=='capacity_true':
    assert min(fm)>=.10-1e-5 and bool((norm<=caps+1e-5).all())
    assert se<1e-5 and max(abs(x) for x in centers(train_first,actual.numpy(),pairs).values())<1e-5
    arm_norms=norm
   else:
    assert torch.allclose(norm,arm_norms,rtol=1e-5,atol=1e-6) and float((C@actual).abs().max())<1e-5
   assert float((actual[:,0]+actual[:,1]).norm())<1e-5
   emit({'stage':'installed_fit','mode':fit_label,'true_solver':mode,'norms':norm.tolist(),'first_margins':fm.tolist(),'STOP_margins':sm.tolist(),'STOP_score_delta_max':se,'EOS_frozen':True,'actor_common_delta_norm':float((actual[:,0]+actual[:,1]).norm()),'train_pair_centers':centers(train_first,actual.numpy(),pairs),'delta_sha':sha(actual)})
   try:
    with torch.no_grad():l.w_projector.index_copy_(1,idx,newW)
    assert digest(c,omit_W=True)==noW and sha(l.w_projector[:,other])==otherW
    panel(fit_label)
    installed=owner()
    for case in cases:stop(case)
    assert owner()==installed
   finally:
    with torch.no_grad():l.w_projector.index_copy_(1,idx,oldW)
   assert owner()==pin;emit({'stage':'W_restore','mode':fit_label,'exact':True})
 emit({'stage':'summary','status':'complete','owner':owner()})
finally:c.close()
