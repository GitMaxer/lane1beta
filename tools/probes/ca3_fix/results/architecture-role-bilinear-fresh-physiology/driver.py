"""Issue #22 8139879370: fixed fresh native A training + read-only CA3 source diagnostic."""
import argparse,copy,functools,dataclasses,json,random,sys,types
from pathlib import Path
from contextlib import contextmanager,ExitStack
import numpy as np
import scope_policy as policy
import torch
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat,ExternalEvaluationBackupCache
from ziwago.organism.trainer_handoff import data_sha256 as sha,runtime_source_sha256
from ziwago.cognition.language.parts.readout_math import ReadoutMath
from ziwago.app.data import TokenizedDialogPair
from tools.probes.native_full_vocab_retention import Case,free,check_vocab,digest
p=argparse.ArgumentParser();p.add_argument('--mode',choices=('phase','paired'),required=True);p.add_argument('--address-mode',choices=('mixed','ordered'),required=True);p.add_argument('--binding-mode',choices=('neutral','intact','reverse'),required=True);p.add_argument('--assets',type=Path,required=True);p.add_argument('--seed',type=int,choices=(2153,2161),required=True);p.add_argument('--panel',choices=('short','long_fragment'),required=True);p.add_argument('--arms',nargs='+',choices=('control','cue-off'),default=['control','cue-off']);p.add_argument('--reverse',action='store_true');p.add_argument('--schedule',choices=('balanced','mirrored','blocked'),default='balanced');p.add_argument('--order',choices=('reverse_colors','balanced_colors'),required=True);a=p.parse_args()
import hashlib
def mix_code(key,j):
 return int.from_bytes(hashlib.blake2b(str(key).encode('ascii')+bytes([j]),digest_size=8,person=b'CA3-address-v1').digest(),'little')%2048
def address(token_ids,normalize=True):
 # Both ablations reserve identical 3*number_of_unique_ids bits for normal short clauses.
 # First bit identity, other two either identity (sham) or observed adjacent content-token relations.
 seq=list(map(int,token_ids));unique={}
 for i,t in enumerate(seq):
  if t not in unique:
   unique[t]=(seq[i-1] if i>0 else -1,seq[i+1] if i+1<len(seq) else -2)
 out=torch.zeros(2048,dtype=torch.float32);used=set()
 # Deterministic collision resolution independent of sequence order beyond actual neighbor keys.
 for t in sorted(unique):
  prev,nxt=unique[t]
  keys=(t,t,t)if a.address_mode=='mixed' else (t,(t,prev),(t,nxt))
  for j,key in enumerate(keys):
   if len(used)==2048:break
   b=mix_code(key,j)
   while b in used:b=(b+1)%2048
   used.add(b)
 out[list(used)]=1.
 return torch.nn.functional.normalize(out+1e-8,p=2,dim=0) if normalize else out
ReadoutMath.compute_cortical_sdr2048=staticmethod(address)
torch.set_num_threads(1);random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed)
def emit(x):print(json.dumps(x,allow_nan=False),flush=True)
c=Flat(root=a.assets,workers=1,cpu_threads=1,seed=a.seed,cortical_shape=(4,256),speech_representation='coincidence',collect_telemetry=False)
ids=list(range(50257));l=c.spiking_language_loop;l.ensure_tokens(ids);check_vocab(c,ids);r=c.dendritic_plateau_readout
# Fresh four-name role recombination: two disjoint train pairs, two novel crossed pairs.
names,obj0,obj1,cal_obj={2153:(('Sarah','John','Helen','Paul'),'cup','box','plate'),2161:(('Rebecca','Peter','Laura','Mark'),'key','bag','ring')}[a.seed]
pairs=(names[:2],names[2:],(names[0],names[2]),(names[1],names[3]))
cases=[]
for gi,(left,right) in enumerate(pairs):
 for obj in ((obj0,obj1)if gi<2 else (obj0,)):
  for ass in (0,1):
   giver,receiver=(left,right)if ass==0 else (right,left)
   for role in (0,1):
    answer=(giver,receiver)[role];target=c.encode_text(answer);assert len(target)==1
    for form in ('active','passive'):
     split='train'if gi<2 and obj==obj0 and form=='active'else 'heldout'
     prompt=(f'{giver} gave {receiver} a {obj}. 'if form=='active'else f'{receiver} received a {obj} from {giver}. ')+(f'Who gave the {obj}?'if role==0 else f'Who received the {obj}?')
     pair=f'{split}-{obj}_p{gi}-{form}-{ass}'
     cases.append(Case(f'{pair}-{role}','A',split,form,prompt,target[0],answer,pair,ass,role))
cases.sort(key=lambda x:(x.split!='train',x.pair,x.role))
assert len(cases)==48 and sum(x.split=='train'for x in cases)==8 and len({tuple(c.encode_text(x.prompt))for x in cases})==48
assert a.order=='balanced_colors' and a.schedule=='balanced' and not a.reverse
from ziwago.cognition.language.query_preparation import fit_phase_map,validate_phase_map
from ziwago.cognition.language.role_alignment import fit_alignment,paired_query
assert cal_obj not in (obj0,obj1)
paired_events=[];calibration_prompts=[]
for base in pairs[:2]:
 for obj in (obj0,cal_obj):
  for ass in (0,1):
   giver,receiver=base if ass==0 else base[::-1]
   active=f'{giver} gave {receiver} a {obj}.';inverse=f'{receiver} received a {obj} from {giver}.'
   paired_events.append((c.encode_text(active),c.encode_text(inverse)))
   for role in (0,1):
    calibration_prompts.append(active+' '+(f'Who gave the {obj}?'if role==0 else f'Who received the {obj}?'))
assert len(paired_events)==8 and len(calibration_prompts)==16
assert not set(calibration_prompts)&{x.prompt for x in cases if x.split=='heldout'}
alignment=fit_alignment(paired_events);phase=fit_phase_map(c,calibration_prompts)
c.voice_phase_map=validate_phase_map(dict(phase,alignment=alignment))
assert all(paired_query(q,c.voice_phase_map)==p for p,q in paired_events)
# Source-only role induction: two variable sites seen to exchange token IDs
# under the TRAIN actor swap. No response identity or heldout used to fit.
from ziwago.cognition.language import query_preparation as qp
from torch.nn.functional import normalize
ref=alignment['reference'];nr=len(ref)
slots=[i for i,t in enumerate(ref)if t is None]
training_cases=[z for z in cases if z.split=='train']
# Actual paired TRAIN source inputs with same question, opposing assignments.
changed_sets=[]
for gi in (0,1):
 for role in (0,1):
  rr=sorted([z for z in training_cases if z.pair.split('-')[1].endswith(f'p{gi}')and z.role==role],key=lambda z:z.assignment)
  assert len(rr)==2
  x,y=[c.encode_text(z.prompt)for z in rr]
  changed_sets.append({i for i in slots if x[i]!=y[i]})
actors=sorted(set.intersection(*changed_sets))
assert len(actors)==2 and len(slots)==3
def question_vector(core,ids):
 return normalize(torch.stack([normalize(core.get_vec64(t),dim=0)for t in ids[nr:]]).sum(0),dim=0)
question_pairs=[]
for gi in (0,1):
 for ass in (0,1):
  rr=sorted([z for z in training_cases if z.pair.split('-')[1].endswith(f'p{gi}')and z.assignment==ass],key=lambda z:z.role)
  assert len(rr)==2
  question_pairs.append([question_vector(c,c.encode_text(z.prompt))for z in rr])
qs=torch.stack([torch.stack(x)for x in question_pairs])
center=qs.mean((0,1));axis=normalize((qs[:,0]-qs[:,1]).mean(0),dim=0)
scale=float(((qs-center)@axis).abs().max());assert scale>1e-6
binding_receipt={'mode':a.binding_mode,'actor_sites':actors,'variable_sites':slots,'question_axis':axis.tolist(),'question_center':center.tolist(),'scale':scale,
                 'source_calibration_sha':sha(qs)}
original_prepare=qp.prepare_ordered_residual_input
last_binding=None
def bound_prepare(core,prompt,native,**kw):
 global last_binding
 raw,report=original_prepare(core,prompt,native,**kw)
 ids=report['sensory_ids'];last_binding={'supported':False}
 if len(ids)<=nr or any(t is not None and ids[i]!=t for i,t in enumerate(ref)):
  return raw,report
 # All slot vectors enter the cue. No lookup of selected answer or target role.
 vs=[normalize(core.get_vec64(ids[i]).to(raw),dim=0)for i in slots]
 content=normalize(torch.stack(vs).sum(0),dim=0)
 left,right=[normalize(core.get_vec64(ids[i]).to(raw),dim=0)for i in actors]
 if float((left-right).norm())<1e-6 or float(content.norm())<1e-6:
  return raw,report
 direction=normalize(left-right,dim=0)
 qv=question_vector(core,ids).to(raw)
 q=float(((qv-center.to(raw))@axis.to(raw))/scale)
 q=max(-.5,min(.5,.5*q))
 q=q if a.binding_mode=='intact'else -q if a.binding_mode=='reverse'else 0.
 relational=normalize(content+q*direction,dim=0)
 out=normalize(raw+.5*relational,dim=0)
 last_binding={'supported':True,'q':q,'raw_sha':sha(raw),'new_sha':sha(out),'sensory_sha':sha(ids)}
 # same single subsequent temporal transmission, no output logits modified.
 report['ordered_input']=out.detach().cpu().numpy().copy()
 return out,report
qp.prepare_ordered_residual_input=bound_prepare

phase_receipt={'hash':sha(c.voice_phase_map),'rms':c.voice_phase_map['rms'].tolist(),'calibration_ids':[c.encode_text(x)for x in calibration_prompts],'calibration_events':paired_events,'alignment':alignment}
assert c.learning_enabled and c.life.learning_enabled and l.learning_enabled and not c.life.cfg.language_full_window and not getattr(c,'ca3_fragment_address',False)
def owner():
 return {'digest':digest(c),'clock':int(c.chemistry.tick),'W':sha(l.w_projector),'bank':sha((r.w_ca3_attractors,r.w_ca3_sdr,r.w_ca3_salience,r.sdr_column_usage)),'poles':len(r.w_ca3_attractors),'episodes':len(c.life.hippo.episodic.episodes),'phase':c.chemistry.phase,'Ado':c.chemistry.zone_ado.tolist()}
@contextmanager
def hook(obj,name,fn):
 had=name in vars(obj);prior=vars(obj).get(name);setattr(obj,name,fn)
 try:yield
 finally:
  if had:setattr(obj,name,prior)
  else:delattr(obj,name)
def tensor(t):return {'sha':sha(t),'values':t.detach().cpu().tolist()}
def sdr(t):return {'sha':sha(t),'active':t.nonzero().flatten().tolist()}
def frame(f):
 mask=l._final_zonal_source_mask(f) if getattr(f,'mesh_activity',None) is not None else None
 return {'tick':int(f.tick_id),'cortical':int(f.spikes_by_zone.count_nonzero()),'zonal':int(mask.count_nonzero()) if isinstance(mask,torch.Tensor) else None,'raster_sha':sha(f.spikes_by_zone),'mesh_sha':sha(f.mesh_final_source)}
def candidates(readout,result):
 vec,info=result;rows=[]
 for rank,(score,v) in enumerate(info,1):
  matches=[i for i,x in enumerate(readout.w_ca3_attractors) if torch.equal(x,v)]
  rows.append({'rank':rank,'score':float(score),'matching_ids':matches,'vector_sha':sha(v)})
 return {'output':tensor(vec),'candidates':rows,'top_id':int(readout.last_top_pole_idx),'top_resonance':float(readout.last_top_pole_resonance),'no_match':bool(readout.last_ca3_no_match)}
def shadow_readout():
 return types.SimpleNamespace(**{k:getattr(r,k).detach().clone() for k in ('w_ca3_attractors','w_ca3_sdr','w_ca3_salience','sdr_column_usage')})
def detached_dense(proxy,token_ids):
 return Flat.compute_stimulus_vec64(proxy,token_ids)
def eval_cases(label,items,*,release=True):
 before=owner();allrows=[]
 # Detached encoder and temporal codec; never invoke alternate cue on live core.
 vsa=copy.deepcopy(c.vsa_encoder); codec=copy.deepcopy(c.temporal_codec)
 cache_vec={}; proxy=types.SimpleNamespace(temporal_mode=c.temporal_mode,temporal_codec=codec)
 def get_vec(t):
  if t not in cache_vec:
   cache_vec[t]=c._vec64_cache[t].detach().clone() if t in c._vec64_cache else vsa.project_token_to_cortex(t).detach().clone()
  return cache_vec[t].clone()
 proxy.get_vec64=get_vec
 proxy._transmit_temporal_vector=types.MethodType(Flat._transmit_temporal_vector,proxy)
 with ExternalEvaluationBackupCache() as cache:
  for case in items:
   traces=[];windows=[];distributions=[];prep=[];neural=[];phase={"position":None}
   oc=r.clean_up_stimulus_in_ca3_attractor;op=c._prepare_language_query;ow=c.life.present;od=c._language_token_distribution
   @functools.wraps(oc)
   def clean(q,*args,**kwargs):
    caller=sys._getframe(1);loc=caller.f_locals
    relevant=caller.f_code.co_name=='compute_clause_attractor_poles'
    if not relevant:return oc(q,*args,**kwargs)
    line=caller.f_lineno
    path='fallback' if 'c_ids' in loc and line>=5580 else ('subclause' if line>=5547 else 'primary')
    source=list(loc['c_ids'] if path=='fallback' else loc['sub_ids'] if path=='subclause' else loc['content_ids'])
    source_text=loc['cleaned_utt'] if path=='fallback' else loc.get('cl')
    all_ids=list(loc['u_ids'] if path=='fallback' else loc.get('cl_ids',[]))
    qs=kwargs.get('q_sdr2048'); recent=kwargs.get('recent_poles')
    result=oc(q,*args,**kwargs)
    actual=candidates(r,result)
    row={'line':line,'path':path,'source_text':source_text,'all_ids':all_ids,'source_ids':source,'pieces':[c.decode_token(t) for t in source],'query':tensor(q),'sdr':sdr(qs),'actual':actual}
    if path=='fallback':
     # Source wrapper captures actual stock result then uses detached exact bank and
     # deterministic source dense/SDR law. Compare exact replay before any alternate.
     pieces={t:c.decode_token(t) for t in set(all_ids+source)}
     proxy.decode_token=lambda t:pieces[t]
     bank=shadow_readout();rp=[v.detach().clone() for v in recent] if recent else None
     stock_q=detached_dense(proxy,source);stock_s=ReadoutMath.compute_cortical_sdr2048(source,False)
     stock=candidates(bank,ReadoutMath.clean_up_stimulus_in_ca3_attractor(bank,stock_q,stock_s,recent_poles=rp))
     match=sha(stock_q)==sha(q) and sha(stock_s)==sha(qs) and stock==actual
     row['detached']={'stock_exact':match,'status':'abstain_provenance'}
     if match:
      full_q=detached_dense(proxy,all_ids);full_s=ReadoutMath.compute_cortical_sdr2048(all_ids,False)
      full=candidates(bank,ReadoutMath.clean_up_stimulus_in_ca3_attractor(bank,full_q,full_s,recent_poles=rp))
      ambiguous=any(len(x['matching_ids'])!=1 for x in stock['candidates']+full['candidates'])
      row['detached']={'stock_exact':True,'status':'abstain_ambiguous' if ambiguous else 'source_only','all_ids':all_ids,'pieces':[pieces[t] for t in all_ids],'query':tensor(full_q),'sdr':sdr(full_s),'result':full}
    traces.append(row)
    return result
   @functools.wraps(op)
   def prepare(prompt,q,*args,**kwargs):
    global last_binding
    last_binding={'supported':False,'reason':'no_single_pole_binding'}
    out=op(prompt,q,*args,**kwargs)
    prep.append({'raw':tensor(q),'chosen':tensor(out[0]),'poles':[tensor(v) for v in out[1]],'selected_ids':list(c.last_selected_ca3_pole_indices),'resonances':list(c.last_selected_ca3_pole_resonances),'mode':kwargs.get('query_preparation_mode','native'),'trajectory':copy.deepcopy(c.last_cortical_trajectory_trace),'bindings':dict(c.role_filler_binder.extract_slot_bindings(prompt)),'input_ids':c.encode_text(prompt),'calibrated_transport_ids':paired_query(c.encode_text(prompt),c.voice_phase_map),'binding':copy.deepcopy(last_binding)})
    return out
   @functools.wraps(ow)
   def present(*args,**kwargs):
    out=ow(*args,**kwargs);windows.append([frame(f) for f in out.zone_event_frames]);return out
   @functools.wraps(od)
   def dist(q,prefix,pos,*args,**kwargs):
    if policy.ablation:kwargs['ablation']=dict(policy.ablation)
    policy.eval_scope=(label,case.key)if int(pos)==0 else None
    phase['position']=int(pos)
    try:out=od(q,prefix,pos,*args,**kwargs)
    finally:policy.eval_scope=None;phase['position']=None
    tokens,scores,f,_=out
    assert tokens==ids and torch.isfinite(scores).all()
    if int(pos)==0:policy.observe(label,case.key,f,l)
    distributions.append({'position':int(pos),'prefix':list(prefix),'query_sha':sha(q),'read':tensor(l.decoder_input(l.last_features)),'score_sha':sha(scores),'eventful':bool(l.last_spike_nonzero),'winner':int(scores.argmax()) if l.last_spike_nonzero else None,'visible_frames':[frame(t) for t in f.zone_event_frames],'zone_atp':c.chemistry.zone_atp.tolist(),'zone_ado':c.chemistry.zone_ado.tolist(),'zone_load':c.chemistry.zone_load.tolist()})
    return out
   zones={id(col.pyr):i for i,col in enumerate(c.moe_cortex.columns)}
   pool_type=type(c.moe_cortex.columns[0].pyr)
   original_pool_step=pool_type.step
   def stats(t):
    if not isinstance(t,torch.Tensor):return None
    t=t.detach().float()
    return [float(t.mean()),float(t.min()),float(t.max()),float(t.norm())]
   @functools.wraps(original_pool_step)
   def pool_step(pool,*args,**kwargs):
    zone=zones.get(id(pool))
    capture=zone is not None and phase['position']==0
    if capture:
     pre={k:stats(getattr(pool,k,None)) for k in ('ca','energy','ado_i','theta','theta_base','v_s','ip_gain','v_d','v_a')}
     drives={k:stats(args[i] if len(args)>i else kwargs.get(k)) for i,k in enumerate(('g_ampa','g_nmda','g_gaba','i_ext'))}
     clock=int(c.chemistry.tick)
     ado=float(c.chemistry.zone_ado[zone])
    result=original_pool_step(pool,*args,**kwargs)
    if capture:
     neural.append({'zone':zone,'clock':clock,'zone_ado':ado,'zone_atp':float(c.chemistry.zone_atp[zone]),'pre':pre,'drives':drives,
        'v_pre':stats(result.v_s_pre_reset),'theta_eff':stats(result.theta_eff),
        'max_voltage_margin':float((result.v_s_pre_reset-result.theta_eff).max()),
        'spikes':int(result.s.count_nonzero())})
    return result
   with ExitStack() as stack:
    if label!='initial' and not label.startswith('after_A1') and not label.startswith('after_A2'):
     stack.enter_context(hook(pool_type,'step',pool_step))
    for obj,name,fn in [(r,'clean_up_stimulus_in_ca3_attractor',clean),(c,'_prepare_language_query',prepare),(c.life,'present',present),(c,'_language_token_distribution',dist)]:
     stack.enter_context(hook(obj,name,fn))
    result=free(c,case,ids,cache,recovery=1,release=release,max_tokens=3)
   assert len(distributions)==len(result['full_rank']) and all(x['eventful']==y['eventful'] for x,y in zip(distributions,result['full_rank']))
   allrows.append(result|{'cleanup':traces,'prep':prep,'distributions':distributions,'physical_windows':windows,'neural':neural,'release':release})
   emit({'stage':'free','label':label,'arm':policy.arm,'case':case.key,'row':allrows[-1]})
 assert owner()==before
 emit({'stage':'restore','label':label,'arm':policy.arm,'owner':before,'n':len(items),'exact':True})
 return allrows
def train(wave,family="A"):
 before=owner(); rows=[];learns=[]
 base=[x for x in cases if x.family==family and x.split=='train'];assert len(base)==8 and all(base[i].pair==base[i+1].pair for i in range(0,8,2))
 schedule=[]
 for repetition in range(3):
  for j in range(4):
   pair=base[2*j:2*j+2]
   reverse=a.order=='reverse_colors' or (a.order=='balanced_colors' and ((wave-1)*3+repetition+j)%2==1)
   if a.schedule=='mirrored':reverse=not reverse
   schedule.extend(pair[::-1] if reverse else pair)
 if a.schedule=='blocked':
  # Stable grouping equal counts, first class alternates by wave, no outcome dependent choice.
  lead=base[(wave-1)%2].color
  schedule=sorted(schedule,key=lambda x:x.color!=lead)
 pairs=[TokenizedDialogPair('ask_to_test_ca3_source',c.encode_text(x.prompt),[x.target],1.,split='train')for x in schedule]
 od=c._language_token_distribution;ol=l.learn
 @functools.wraps(od)
 def dist(q,prefix,pos,*args,**kwargs):
  out=od(q,prefix,pos,*args,**kwargs);tokens,scores,f,_=out
  assert tokens==ids and torch.isfinite(scores).all()
  rows.append({'position':int(pos),'prefix':list(prefix),'eventful':bool(l.last_spike_nonzero),'score_sha':sha(scores),'frames':[frame(t) for t in f.zone_event_frames]})
  return out
 @functools.wraps(ol)
 def learn(out,target,*args,**kwargs):
  result=ol(out,target,*args,**kwargs);learns.append({'target':int(target),'updated':bool(result.get('updated')),'frames':[int(f.tick_id) for f in out.zone_event_frames]});return result
 modules=('spiking','dendritic','hippocampus')
 if family=='B' and policy.arm=='no-dendritic':modules=('spiking','hippocampus')
 if family=='B' and policy.arm=='no-hippo':modules=('spiking','dendritic')
 c.life.cfg.language_full_window=True
 try:
  with hook(c,'_language_token_distribution',dist),hook(l,'learn',learn):
   result=c.train_wave_with_neuromodulator_reward(pairs,wave_idx=wave,training_modules=modules,mesh_recovery_extra_windows=0)
 finally:c.life.cfg.language_full_window=False
 after=owner();emit({'stage':'train','arm':policy.arm,'family':family,'wave':wave,'order':a.order,'actual_schedule':[x.key for x in schedule],'before':before,'after':after,'ticks':after['clock']-before['clock'],'scores':rows,'credits':learns,'declared_positions':48,'requested_modules':list(modules),'actual_modules':result.get('training_modules'),'receipt':{k:result.get(k) for k in ('pairs','tokens','tokens_trained','spiking_token_updates','spiking_mesh_winner_tokens','spiking_eventless_tokens','physiology_blocked_pairs')}})
 check_vocab(c,ids)
def durable():
 return {'W':sha(l.w_projector),'bank':owner()['bank'],**policy.rep(c),**policy.column_weights(c)}
def phys():
 return {'ach':float(c.chemistry.s.ach),'chemistry_actuation_enabled':bool(c.chemistry_actuation_enabled),'zone_ado':c.chemistry.zone_ado.tolist(),'zone_atp':c.chemistry.zone_atp.tolist(),'zone_load':c.chemistry.zone_load.tolist(),'pyr':[
 {k:float(getattr(col.pyr,k).detach().float().mean()) for k in ('ca','ado_i','theta','theta_base','energy','ip_gain')} for col in c.moe_cortex.columns]}
def reversible(label,items,mode):
 global l,r
 pin=owner(); snap=c.export_runtime_state()
 rng=(random.getstate(),np.random.get_state(),torch.get_rng_state());ds=durable();p0=phys()
 if mode=='theta2':
  for _ in range(2):c.life.tick(c,torch.zeros(c.moe_cortex.n_in))
  theta=[col.pyr.theta_base.detach().clone()for col in c.moe_cortex.columns]
  assert durable()==ds
  c.load_runtime_state(snap,remove_missing_attributes=True);l=c.spiking_language_loop;r=c.dendritic_plateau_readout
  random.setstate(rng[0]);np.random.set_state(rng[1]);torch.set_rng_state(rng[2])
  assert owner()==pin and durable()==ds and phys()==p0
  with torch.no_grad():
   for col,t in zip(c.moe_cortex.columns,theta):col.pyr.theta_base.copy_(t)
 ticks=2 if mode=='quiet2' else 0
 if mode=='ado75':
  with torch.no_grad():c.chemistry.zone_ado.mul_(.75)
 for _ in range(ticks):c.life.tick(c,torch.zeros(c.moe_cortex.n_in))
 before=owner();d2=durable();qualified=d2==ds and c.chemistry.is_awake and before['clock']-pin['clock']==ticks
 emit({'stage':'intervention','label':label,'mode':mode,'before':pin,'after':before,'durable_before':ds,'durable_after':d2,'qualified':qualified,'phys_before':p0,'phys_after':phys(),'ticks':ticks})
 alt=eval_cases(label,items) if qualified else []
 if qualified:assert owner()==before and durable()==ds
 c.load_runtime_state(snap,remove_missing_attributes=True);l=c.spiking_language_loop;r=c.dendritic_plateau_readout
 random.setstate(rng[0]);np.random.set_state(rng[1]);torch.set_rng_state(rng[2])
 assert pin==owner() and durable()==ds and phys()==p0
 emit({'stage':'intervention_restore','label':label,'mode':mode,'owner':pin,'exact':True})
 return alt
try:
 emit({'stage':'start','source_commit':'a352312e1feddc8a0db04be4af42655a156bafc4','runtime':runtime_source_sha256(),'torch':torch.__version__,'seed':a.seed,'mode':a.mode,'address_mode':a.address_mode,'phase_receipt':phase_receipt,'binding_receipt':binding_receipt,'cases':[dataclasses.asdict(x)|{'ids':c.encode_text(x.prompt),'pieces':[c.decode_token(t)for t in c.encode_text(x.prompt)]}for x in cases],'owner':owner(),'fixed_training_waves':3,'each_training_repetitions':3,'training_modules':['spiking','dendritic','hippocampus']})
 baseline=eval_cases('initial',cases)
 for i in range(1,4):train(i)
 final=eval_cases('after_A720',cases)
 def met(rows):
  return {f:{'n':sum(x['contrast']==f for x in rows),'exact':sum(x['contrast']==f and x['exact_eos'] for x in rows)}for f in ('active','passive')}
 stock=final
 need=[case for case,row in zip(cases,stock)if row['finish_reason']=='no_mesh_event'and not row['full_rank'][0]['eventful']and not row['decision_ids']]
 assert all(case.key==row['case_id']for case,row in zip(cases,stock))
 emit({'stage':'retry_scope','cases':[x.key for x in need]})
 results={}
 for mode in ('quiet2','ado75','theta2'):
  if not need:continue
  alt=reversible('after_A720_'+mode,need,mode)
  if len(alt)!=len(need):continue
  rr={z['case_id']:z for z in alt}
  chosen=[rr.get(z['case_id'],z)for z in stock]
  results[mode]=met(chosen)
  emit({'stage':'retry_policy','mode':mode,'selected_ids':list(rr),'metrics':results[mode]})
 emit({'stage':'summary','status':'complete','owner':owner(),'initial':met(baseline),'after_A720':met(final),'learned_role_map':dict(c.role_filler_binder.dynamic_stdp_role_map),'retry':results})
finally:c.close()
