"""Stage133: bounded phase-specific native PYR conductance pulse after first response token."""
import argparse,dataclasses,functools,json,random,sys,subprocess
from pathlib import Path
import numpy as np,torch
from torch.nn.functional import normalize
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat,ExternalEvaluationBackupCache
from ziwago.organism.trainer_handoff import data_sha256 as sha,runtime_source_sha256
from ziwago.app.data import TokenizedDialogPair
from tools.probes.native_full_vocab_retention import Case,free,check_vocab,digest
p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--arm',choices=('phase',),required=True);p.add_argument('--seed',type=int,choices=(2453,),default=2453);p.add_argument('--mechanism',choices=('ahp','ado'),required=True);a=p.parse_args()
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
 global active_position
 physiology.clear();active_position=int(pos) if observer_active else None
 try:out=original_components(q,prefix,pos,*args,**kw)
 finally:active_position=None
 if observer_active:
  physical.append({'physiology':list(physiology),'pos':int(pos),'prefix':list(prefix),'actual_query':measure(q),'actual_presented':measure(out[1].presented_input),'feature':measure(l.decoder_input(l.last_features)),'eventful':bool(l.last_spike_nonzero)})
 return out
c._language_token_components=components
# Observe only actual active cells and actual frame source ownership.
active_position=None
physiology=[]
pools={id(col.pyr):i for i,col in enumerate(c.moe_cortex.columns)}
pool_type=type(c.moe_cortex.columns[0].pyr);original_pool=pool_type.step
native_present=c.life.present
window_start=None;window_onset=False
@functools.wraps(original_pool)
def observe_pool(pool,*args,**kw):
 z=pools.get(id(pool))
 active=observer_active and active_position is not None and z is not None
 if active:
  before={'ca_mean':float(pool.ca.mean()),'ca_max':float(pool.ca.max()),'refractory':int((pool.refr>0).sum()),'v_s_mean':float(pool.v_s.mean()),'ado_i_mean':float(pool.ado_i.mean()),'energy_mean':float(pool.energy.mean())}
 pulse=None
 if active:
  clock=int(c.chemistry.tick);ordinal=clock-window_start if window_start is not None else None
  hist=float(kw.get('histamine',0.0));old_block=kw.get('ahp_block')
  block=hist/(hist+.4) if old_block is None else float(old_block)
  assert 0<=block<=1
  before.update({'input_sha':sha((args,kw)),'state_sha':sha((pool.v_s,pool.v_d,pool.v_a,pool.ca,pool.refr,pool.energy,pool.ado_i,pool.theta)),'ordinal':ordinal,'onset':window_onset,'h1_block':block})
  target_tick=4 if fit_label.endswith('_late') else 1 if fit_label.endswith('_early') else None
  delivered=bool(active_position==1 and window_onset and ordinal==target_tick and fit_label.startswith(a.mechanism))
  if delivered:
   if a.mechanism=='ahp':
    new_block=block+.10*(1-block)
    kw['ahp_block']=new_block
    dose=.08*pool.ca.detach()*(new_block-block)*max(1.,float(kw.get('rate_ceiling',1.)))
    pulse={'mechanism':'ahp','fraction':.10,'base_block':block,'actual_block':new_block,'conductance_reduction_mean':float(dose.mean()),'conductance_reduction_max':float(dose.max())}
   else:
    # Only the somatic PYR's already-delivered Ado receptor input.
    # No upstream A1 gain / synchronized chemistry / external input alteration.
    assert pool.external_energy
    old_ado=pool.ado_i.detach().clone()
    pool.ado_i.mul_(.90)
    pulse={'mechanism':'ado','fraction':.10,'actual_before':float(old_ado.mean()),'actual_after':float(pool.ado_i.mean()),'threshold_reduction_mean':float(((old_ado-pool.ado_i)*pool.cfg.ado_theta_gain).mean())}
 try:out=original_pool(pool,*args,**kw)
 finally:
  if pulse is not None and a.mechanism=='ado':
   pool.ado_i.copy_(old_ado)
   assert torch.equal(pool.ado_i,old_ado)
 if active:
  m=out.v_s_pre_reset-out.theta_eff
  physiology.append({'kind':'pool','clock':int(c.chemistry.tick),'zone':z,'before':before,'pulse':pulse,'spikes':int(out.s.count_nonzero()),'margin_max':float(m.max()),'margin_mean':float(m.mean()),'supra':int((m>0).sum()),'v_d_mean':float(out.v_d.mean()),'v_a_mean':float(out.v_a.mean()),'theta_mean':float(out.theta_eff.mean()),'ado':float(c.chemistry.zone_ado[z]),'atp':float(c.chemistry.zone_atp[z])})
 return out
pool_type.step=observe_pool
@functools.wraps(native_present)
def observe_present(*args,**kw):
 global window_start,window_onset
 prior=(window_start,window_onset);window_start=int(c.chemistry.tick);window_onset=kw.get('token_event_at_start',True)
 try:out=native_present(*args,**kw)
 finally:window_start,window_onset=prior
 if observer_active and active_position is not None:
  for f in out.zone_event_frames:
   src=f.mesh_final_source; win=f.mesh_winner_zones
   physiology.append({'kind':'frame','clock':int(f.tick_id),'active':list(f.active_zone_ids),'gate':f.zone_weights.detach().cpu().flatten().tolist(),'raw_zone_spikes':[int(x.count_nonzero()) for x in f.spikes_by_zone],'proposal':int((win>=0).sum()),'final_zonal':int((src>=0).sum()),'final_recurrent':int((src==-2).sum()),'mesh_nonzero':int(f.mesh_activity.count_nonzero()),'onset':kw.get('token_event_at_start',True)})
 return out
c.life.present=observe_present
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
 for timing in ('late','early'):
  fit_label=a.mechanism+'_'+timing
  panel(fit_label)
  for case in cases:stop(case)
 emit({'stage':'summary','status':'complete','owner':owner()})
finally:
 pool_type.step=original_pool
 c.life.present=native_present
