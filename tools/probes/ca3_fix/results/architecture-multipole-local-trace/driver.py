"""Issue #22 8139879370: fixed fresh native A training + read-only CA3 source diagnostic."""
import argparse,copy,functools,dataclasses,json,random,sys,types,os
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
p=argparse.ArgumentParser();p.add_argument('--address-mode',choices=('stock','keep','mixed','ordered'),required=True);p.add_argument('--assets',type=Path,required=True);p.add_argument('--seed',type=int,choices=(2129,2131),required=True);p.add_argument('--panel',choices=('short','long_fragment'),required=True);p.add_argument('--arms',nargs='+',choices=('control','cue-off'),default=['control','cue-off']);p.add_argument('--reverse',action='store_true');p.add_argument('--schedule',choices=('balanced','mirrored','blocked'),default='balanced');p.add_argument('--order',choices=('reverse_colors','balanced_colors'),required=True);a=p.parse_args()
# Retain a lexical polarity operator only; no target or answer label in cue path.
old_content=Flat.clause_content_ids
old_dense=Flat.compute_stimulus_vec64
operators=frozenset(('not','no','never'))
def keep_content(self,token_ids):
 retained=set(old_content(self,token_ids))
 return [t for t in token_ids if t in retained or self.decode_token(t).strip().lower() in operators]
if a.address_mode!='stock':Flat.clause_content_ids=keep_content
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
if a.address_mode in ('mixed','ordered'):ReadoutMath.compute_cortical_sdr2048=staticmethod(address)
torch.set_num_threads(1);random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed)
def emit(x):print(json.dumps(x,allow_nan=False),flush=True)
c=Flat(root=a.assets,workers=1,cpu_threads=1,seed=a.seed,cortical_shape=(4,256),speech_representation='coincidence',collect_telemetry=False)
ids=list(range(50257));l=c.spiking_language_loop;l.ensure_tokens(ids);check_vocab(c,ids);r=c.dendritic_plateau_readout
# Same token bag, different scope of not; both opposing object questions.
pred,objs={2129:('broken',('lamp','clock','mirror','chair')),2131:('empty',('bottle','jar','basket','drawer'))}[a.seed]
cases=[]
for i in (0,1):
 left,right=objs[2*i:2*i+2];split='train'if i==0 else 'heldout'
 for ask in (0,1):
  question=f'Is the {(left,right)[ask]} {pred}?'
  for ass in (0,1):
   answer='yes' if ask==ass else 'no';target=c.encode_text(answer);assert len(target)==1
   clauses=[f'The {left} is '+('not 'if ass!=0 else '')+pred,f'the {right} is '+('not 'if ass!=1 else '')+pred]
   primary=' and '.join(clauses)+'. '+question
   alternate=(' and '.join(clauses[::-1])).capitalize()+'. '+question
   cases.append(Case(f'A-{split}-{i}-{ask}-{answer}','A',split,'primary',primary,target[0],answer,f'A-{split}-{i}-{ask}',ass,ask))
   cases.append(Case(f'B-heldout-{i}-{ask}-{answer}','B','heldout','clause_reversal',alternate,target[0],answer,f'B-heldout-{i}-{ask}',ass,ask))
cases.sort(key=lambda x:(x.family!='A',x.split!='train',x.pair,x.color))
assert len(cases)==16 and len({tuple(c.encode_text(x.prompt))for x in cases})==16
assert a.order=='balanced_colors' and a.schedule=='balanced' and not a.reverse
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
# Native-selected per-clause provenance. Do not infer a pole association from
# synthetic labels, target, or approximate similarity. Abstain on ambiguous source.
arm=os.environ['LANE1_MULTIPOLE_ARM'];assert arm in ('stock','swapped','local')
from ziwago.cognition.language.query_preparation import prepare_ordered_residual_input
from torch.nn.functional import normalize
original_prepare=c._prepare_language_query
last_multi=None
@functools.wraps(original_prepare)
def prepare_multi(prompt,q,*args,**kwargs):
 global last_multi
 last_multi=None
 if arm=='stock':return original_prepare(prompt,q,*args,**kwargs)
 original_sequence=c._prepare_language_sequence
 original_cleanup=r.clean_up_stimulus_in_ca3_attractor
 observed=[];transformed={}
 @functools.wraps(original_cleanup)
 def cleanup(q,*args,**kw):
  caller=sys._getframe(1); result=original_cleanup(q,*args,**kw)
  if caller.f_code.co_name=='compute_clause_attractor_poles' and 5490<=caller.f_lineno<5530 and 'cl_ids' in caller.f_locals:
   observed.append({'source':list(caller.f_locals['cl_ids']),'phase':int(caller.f_locals['tau_phase']),'pole':result[0].detach().clone()})
  return result
 @functools.wraps(original_sequence)
 def sequence(query,poles,*p_args,**p_kw):
  global last_multi
  if len(poles)<=1:return original_sequence(query,poles,*p_args,**p_kw)
  assert len(poles)==2 and not transformed
  matching=[[z for z in observed if torch.equal(z['pole'],p)]for p in poles]
  if any(len(z)!=1 for z in matching) or len({z[0]['phase']for z in matching})!=2:
   last_multi={'arm':arm,'supported':False,'matches':[len(z)for z in matching],'n':len(poles)}
   return original_sequence(query,poles,*p_args,**p_kw)
  sources=[z[0]['source']for z in matching];phases=[z[0]['phase']for z in matching]
  # Actual local clause residuals, exactly two transmissions in both arms.
  tx=[]
  for p,ids in zip(poles,sources):
   raw,_=prepare_ordered_residual_input(c,prompt,p,token_ids=ids)
   t=c._transmit_temporal_vector(raw.to(p));assert t.shape==(64,)and torch.isfinite(t).all()and t.norm()>1e-12
   tx.append(t)
  assigned=tx if arm=='local'else tx[::-1]
  chosen=[normalize(normalize(p,dim=0)+normalize(t.to(p),dim=0),dim=0)for p,t in zip(poles,assigned)]
  transformed.update(poles=chosen)
  last_multi={'arm':arm,'supported':True,'n':len(poles),'native':[sha(p)for p in poles],'chosen':[sha(p)for p in chosen],
              'source_ids':sources,'source_phases':phases,'tx':[sha(t)for t in tx],'assigned':[sha(t)for t in assigned],'clock':int(c.chemistry.tick)}
  return original_sequence(chosen[0],chosen,*p_args,**p_kw)
 with hook(r,'clean_up_stimulus_in_ca3_attractor',cleanup),hook(c,'_prepare_language_sequence',sequence):
  out=original_prepare(prompt,q,*args,**kwargs)
 if transformed:
  assert len(transformed['poles'])==len(out[1])
  return transformed['poles'][0],transformed['poles'],out[2]
 return out
c._prepare_language_query=prepare_multi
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
    caller=sys._getframe(1)
    if caller.f_code.co_name=='cleanup':caller=caller.f_back
    loc=caller.f_locals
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
    out=op(prompt,q,*args,**kwargs)
    prep.append({'raw':tensor(q),'chosen':tensor(out[0]),'poles':[tensor(v) for v in out[1]],'selected_ids':list(c.last_selected_ca3_pole_indices),'resonances':list(c.last_selected_ca3_pole_resonances),'mode':kwargs.get('query_preparation_mode','native'),'multipole_receipt':last_multi})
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
 base=[x for x in cases if x.family==family and x.split=='train'];assert len(base)==4 and base[0].pair==base[1].pair and base[2].pair==base[3].pair
 schedule=[]
 for repetition in range(3):
  for j in range(2):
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
 after=owner();emit({'stage':'train','arm':policy.arm,'family':family,'wave':wave,'order':a.order,'actual_schedule':[x.key for x in schedule],'before':before,'after':after,'ticks':after['clock']-before['clock'],'scores':rows,'credits':learns,'declared_positions':24,'requested_modules':list(modules),'actual_modules':result.get('training_modules'),'receipt':{k:result.get(k) for k in ('pairs','tokens','tokens_trained','spiking_token_updates','spiking_mesh_winner_tokens','spiking_eventless_tokens','physiology_blocked_pairs')}})
 check_vocab(c,ids)
try:
 emit({'stage':'start','runtime':runtime_source_sha256(),'torch':torch.__version__,'seed':a.seed,'address_mode':a.address_mode,'multipole_arm':arm,'predicate':pred,'objects':objs,
       'cases':[dataclasses.asdict(x)|{'ids':c.encode_text(x.prompt),'pieces':[c.decode_token(t)for t in c.encode_text(x.prompt)]}for x in cases],'owner':owner(),'fixed_training_waves':3,'each_training_repetitions':3,'training_modules':['spiking','dendritic','hippocampus']})
 baseline=eval_cases('initial',cases)
 for i in range(1,4):train(i)
 final=eval_cases('after_A360',cases)
 def met(rows):
  return {f:{'exact':sum(x['family']==f and x['exact_eos'] for x in rows),'heldout':sum(x['family']==f and x['split']=='heldout' and x['exact_eos'] for x in rows),'available':sum(x['family']==f and x['full_rank'][0]['eventful']for x in rows)}for f in ('A','B')}
 emit({'stage':'summary','status':'complete','owner':owner(),'initial':met(baseline),'after_A360':met(final)})
finally:c.close()
