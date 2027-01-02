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
p=argparse.ArgumentParser();p.add_argument('--address-mode',choices=('stock','identity','intact','sham'),required=True);p.add_argument('--assets',type=Path,required=True);p.add_argument('--seed',type=int,choices=(2179,2183),required=True);p.add_argument('--panel',choices=('short','long_fragment'),required=True);p.add_argument('--arms',nargs='+',choices=('control','cue-off'),default=['control','cue-off']);p.add_argument('--reverse',action='store_true');p.add_argument('--schedule',choices=('balanced','mirrored','blocked'),default='balanced');p.add_argument('--order',choices=('reverse_colors','balanced_colors'),required=True);a=p.parse_args()
import hashlib,os,re
from torch.nn.functional import normalize
from ziwago.cognition.language import query_preparation as qp
torch.set_num_threads(1);random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed)
def emit(x):print(json.dumps(x,allow_nan=False),flush=True)
c=Flat(root=a.assets,workers=1,cpu_threads=1,seed=a.seed,cortical_shape=(4,256),speech_representation='coincidence',collect_telemetry=False)
ids=list(range(50257));l=c.spiking_language_loop;l.ensure_tokens(ids);check_vocab(c,ids);r=c.dendritic_plateau_readout
# Source-only paired lexical lessons; complete BPE word spans, stable token IDs.
families={2179:(('walk','walking','walked','walker'),('bake','baking','baked','baker')),
          2183:(('jump','jumping','jumped','jumper'),('wash','washing','washed','washer'))}[a.seed]
distractors={2179:(('walkman','walkway','walkingstick','wall'),('bakery','bakeware','bakeries','bank')),
             2183:(('jumpstart','jumpingjack','jumpstarts','jungle'),('washroom','washcloth','washingmachine','wall'))}[a.seed]
# Learn admissible inflection suffixes from independent paired source families.
calibration=(('pack','packing','packed','packer'),('like','liking','liked','liker'))
suffixes=sorted({w[len(os.path.commonprefix(group)):]for group in calibration for w in group})
assert '' in suffixes and 'ing' in suffixes and 'ed' in suffixes and 'er' in suffixes
training_sources=[tuple(g[:2])for g in families];stems=[os.path.commonprefix(g)for g in training_sources]
assert len(stems)==len(set(stems))==2 and all(len(stem)>=3 for stem in stems)
def word_vec(core,w):
 return normalize(torch.stack([normalize(core.get_vec64(t),dim=0)for t in core.encode_text(w)]).mean(0),dim=0)
prototypes=[normalize(torch.stack([word_vec(c,w)for w in g]).mean(0),dim=0)for g in training_sources]
def qualified(w):
 matches=[i for i,s in enumerate(stems)if w.startswith(s)and w[len(s):]in suffixes]
 return matches[0]if len(matches)==1 else None
assert all(qualified(w)==i for i,g in enumerate(training_sources)for w in g)
# Family prototypes and suffix map fitted before any heldout or target ID is consulted.
lexical_receipt={'stems':stems,'suffixes':suffixes,'calibration':calibration,
                 'source_train':training_sources,'prototype_sha':[sha(p)for p in prototypes]}
original_prepare=qp.prepare_ordered_residual_input
last_lex=None
def lexical_prepare(core,prompt,native,**kw):
 global last_lex
 raw,report=original_prepare(core,prompt,native,**kw)
 words=re.findall(r'[A-Za-z]+',core.decode_tokens(report['sensory_ids']).lower())
 supported=[(w,i)for w in words if (i:=qualified(w))is not None]
 last_lex={'qualified':len(supported)==1,'matches':supported,'arm':a.address_mode}
 if len(supported)!=1:return raw,report
 w,i=supported[0]
 if a.address_mode=='stock':return raw,report
 # Match bounded source support, geometry norm and one transmission. Sham obtains
 # a prototype from independent hash of the observed word rather than its learned family.
 index=int.from_bytes(hashlib.blake2b(w.encode(),digest_size=8,person=b'LexSham1').digest(),'little')%2
 v=word_vec(core,w)if a.address_mode=='identity'else prototypes[i if a.address_mode=='intact'else index]
 out=normalize(raw+.25*v.to(raw),dim=0)
 last_lex.update(raw_sha=sha(raw),new_sha=sha(out),source_word=w,prototype_index=i if a.address_mode=='intact'else index if a.address_mode=='sham'else None,word_bpe=core.encode_text(w))
 report['ordered_input']=out.detach().cpu().numpy().copy()
 return out,report
qp.prepare_ordered_residual_input=lexical_prepare
cases=[]
for f,groups,colors in [('A',families,('tan','red')),('B',distractors,('blue','pink'))]:
 for split,indices in [('train',(0,1)),('heldout',(2,3))]:
  for j,idx in enumerate(indices):
   for forms,color in zip(groups,colors):
    w=forms[idx];target=c.encode_text(color);assert len(target)==1
    prompt=f'The word is {w}. Report its code.' if j==0 else f'I observed {w}. What is its code?'
    cases.append(Case(f'{f}-{split}-{j}-{color}',f,split,'morph' if f=='A' else 'untrained',prompt,target[0],color,f'{f}-{split}-{j}',-1,-1))
assert len(cases)==16 and len({tuple(c.encode_text(x.prompt)) for x in cases})==16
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
    global last_lex
    last_lex=None
    out=op(prompt,q,*args,**kwargs)
    prep.append({'raw':tensor(q),'chosen':tensor(out[0]),'poles':[tensor(v) for v in out[1]],'selected_ids':list(c.last_selected_ca3_pole_indices),'resonances':list(c.last_selected_ca3_pole_resonances),'mode':kwargs.get('query_preparation_mode','native'),'lexical_receipt':last_lex})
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
 emit({'stage':'start','runtime':runtime_source_sha256(),'torch':torch.__version__,'seed':a.seed,'address_mode':a.address_mode,'families':families,'lexical_calibration':lexical_receipt,'blend_weight':.25,
       'cases':[dataclasses.asdict(x)|{'ids':c.encode_text(x.prompt),'pieces':[c.decode_token(t)for t in c.encode_text(x.prompt)]}for x in cases],'owner':owner(),'fixed_training_waves':3,'each_training_repetitions':3,'training_modules':['spiking','dendritic','hippocampus']})
 baseline=eval_cases('initial',cases)
 for i in range(1,4):train(i)
 final=eval_cases('after_A360',cases)
 def met(rows):
  return {f:{'exact':sum(x['family']==f and x['exact_eos'] for x in rows),'heldout':sum(x['family']==f and x['split']=='heldout' and x['exact_eos'] for x in rows),'available':sum(x['family']==f and x['full_rank'][0]['eventful']for x in rows)}for f in ('A','B')}
 stock=[row for row in final if row['family']=='A']
 need=[case for case,row in zip([x for x in cases if x.family=='A'],stock)if row['finish_reason']=='no_mesh_event' and not row['full_rank'][0]['eventful']and not row['decision_ids']]
 emit({'stage':'retry_scope','cases':[x.key for x in need]})
 results={}
 for mode in ('quiet2','ado75','theta2'):
  if not need:continue
  alt=reversible('after_A360_'+mode,need,mode)
  if len(alt)!=len(need):continue
  rr={z['case_id']:z for z in alt};chosen=[rr.get(z['case_id'],z)for z in stock]
  results[mode]=met(chosen)
  emit({'stage':'retry_policy','mode':mode,'selected_ids':list(rr),'metrics':results[mode]})
 emit({'stage':'summary','status':'complete','owner':owner(),'initial':met(baseline),'after_A360':met(final),'retry':results})
finally:c.close()
