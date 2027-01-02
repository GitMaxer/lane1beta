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
p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--seed',type=int,choices=(1913,1921,1961),required=True);p.add_argument('--panel',choices=('short','long_fragment'),required=True);p.add_argument('--arms',nargs='+',choices=('control','cue-off'),default=['control','cue-off']);p.add_argument('--reverse',action='store_true');p.add_argument('--schedule',choices=('balanced','mirrored','blocked'),default='balanced');p.add_argument('--order',choices=('reverse_colors','balanced_colors'),required=True);a=p.parse_args()
torch.set_num_threads(1);random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed)
def emit(x):print(json.dumps(x,allow_nan=False),flush=True)
c=Flat(root=a.assets,workers=1,cpu_threads=1,seed=a.seed,cortical_shape=(4,256),speech_representation='coincidence',collect_telemetry=False)
ids=list(range(50257));l=c.spiking_language_loop;l.ensure_tokens(ids);check_vocab(c,ids);r=c.dendritic_plateau_readout
# Two panels crossed with both seeds; fixed before examining any outputs.
palettes={'short':(('tan','red'),('blue','pink')),'long_fragment':(('black','white'),('purple','orange'))}
objects={'short':{'A':(('hat','cup'),('jar','rug')),'B':(('pen','box'),('bag','mat'))},'long_fragment':{'A':(('xylophone','kaleidoscope'),('telescope','accordion')),'B':(('hippopotamus','caterpillar'),('typewriter','harmonica'))}}
cases=[]
if a.seed==1913:
 objects['short']={'A':(('ring','chair'),('plate','candle')),'B':(('glass','brick'),('towel','wheel'))}
if a.seed==1921:
 objects['short']={'A':(('bowl','lamp'),('fork','bench')),'B':(('shoe','dish'),('shelf','brush'))}
if a.seed==1949:
 objects['short']={'A':(('shell','frame'),('crab','stool')),'B':(('tent','belt'),('block','tray'))}
if a.seed==1951:
 objects['short']={'A':(('comb','book'),('sock','sponge')),'B':(('kite','bottle'),('tub','scarf'))}
if a.seed==1961:
 objects['short']={'A':(('glove','drum'),('flute','brush')),'B':(('broom','strap'),('vase','plank'))}
if a.reverse:
 palettes[a.panel]=palettes[a.panel][::-1];objects[a.panel]['A'],objects[a.panel]['B']=objects[a.panel]['B'],objects[a.panel]['A']
for f,colors in zip(('A','B'),palettes[a.panel]):
 for split,objs in zip(('train','heldout'),objects[a.panel][f]):
  for i,obj in enumerate(objs):
   for color in colors:
    target=c.encode_text(color);assert len(target)==1,(color,target)
    prompt=(f'The {obj} is painted {color}. Report its color.' if i==0 else f'A {color} {obj} sits here. Name its color.')
    cases.append(Case(f'{f}-{split}-{i}-{color}',f,split,a.panel,prompt,target[0],color,f'{f}-{split}-{i}',-1,-1))
assert len(cases)==16 and len({tuple(c.encode_text(x.prompt)) for x in cases})==16
assert a.order=='balanced_colors' and ((a.seed,a.panel,a.reverse) in [(1913,'short',False),(1921,'short',False),(1949,'short',False),(1951,'short',False),(1961,'short',False)])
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
    out=op(prompt,q,*args,**kwargs)
    prep.append({'raw':tensor(q),'chosen':tensor(out[0]),'poles':[tensor(v) for v in out[1]],'selected_ids':list(c.last_selected_ca3_pole_indices),'resonances':list(c.last_selected_ca3_pole_resonances),'mode':kwargs.get('query_preparation_mode','native')})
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
 return {'zone_ado':c.chemistry.zone_ado.tolist(),'zone_atp':c.chemistry.zone_atp.tolist(),'zone_load':c.chemistry.zone_load.tolist(),'pyr':[
 {k:float(getattr(col.pyr,k).detach().float().mean()) for k in ('ca','ado_i','theta','theta_base','energy','ip_gain')} for col in c.moe_cortex.columns]}
def reversible(label,items,mode):
 global l,r
 pin=owner(); snap=c.export_runtime_state()
 rng=(random.getstate(),np.random.get_state(),torch.get_rng_state());ds=durable();p0=phys()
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
def metrics(rows):
 return {f:{'exact':sum(x['family']==f and x['exact_eos'] for x in rows),'heldout':sum(x['family']==f and x['split']=='heldout' and x['exact_eos']for x in rows),'available':sum(x['family']==f and bool(x['full_rank'] and x['full_rank'][0]['eventful'])for x in rows)}for f in ('A','B')}
def conditional(label,items,stock):
 # Execute a native stock generation first. Retry once from the same
 # restored owner ONLY when the original first decision had no event.
 assert len(items)==len(stock)
 pin=owner()
 need=[case for case,row in zip(items,stock) if row['finish_reason']=='no_mesh_event' and not row['full_rank'][0]['eventful'] and not row['decision_ids']]
 retry=reversible(label+'_retry',need,'quiet2') if need else []
 assert owner()==pin
 if len(retry)!=len(need):
  emit({'stage':'policy_abstain','label':label,'need':[x.key for x in need]})
  return []
 rr={row['case_id']:row for row in retry}
 chosen=[rr.get(row['case_id'],row) for row in stock]
 # Selected rows remain separately identified actual native rollouts,
 # not invented continuous trajectories. Every original eventful row is retained.
 emit({'stage':'conditional','label':label,'owner':pin,'stock_label':label.removesuffix('_conditional'),'retry_label':label+'_retry',
  'stock_n':len(stock),'retry_ids':list(rr),'stock_eventful_kept':sum(bool(x['full_rank'][0]['eventful']) for x in stock),
  'retry_eventful':sum(bool(x['full_rank'][0]['eventful']) for x in retry),
  'extra_ticks':sum(x['physical_ticks'] for x in retry)+2*len(retry),
  'stock_ticks':sum(x['physical_ticks'] for x in stock),
  'selected':[{ 'case':x['case_id'],'from':'retry'if x['case_id']in rr else 'stock','receipt':x['observed_receipt_sha256'],'eventful':x['full_rank'][0]['eventful'],'exact':x['exact_eos']}for x in chosen], 'metrics':metrics(chosen)})
 return chosen
def score_record(read,W,target):
 scores=read.to(W)@W
 def ranks(t):
  return {'score':float(scores[t]),'rank':1+int((scores>scores[t]).count_nonzero())}
 eos=int(c.eos_token_id);content=scores.clone();content[eos]=-torch.inf
 return {'score_sha':sha(scores),'winner':int(scores.argmax()),'non_eos_diagnostic_winner':int(content.argmax()),
 'target':ranks(target),'EOS':ranks(eos),'old':{str(t):ranks(t)for t in a_ids},'new':{str(t):ranks(t)for t in b_ids}}
def cross_w(label,br,mode,preW,items):
 global l,r
 pin=owner();snap=c.export_runtime_state();ds=durable();p0=phys()
 rng=(random.getstate(),np.random.get_state(),torch.get_rng_state());postW=l.w_projector.detach().clone()
 assert sha(postW)==pin['W'] and preW.shape==postW.shape
 eos=int(c.eos_token_id)
 cols={'new':b_ids,'new-EOS':b_ids+[eos],'all-five':a_ids+b_ids+[eos],
       'blend25':a_ids+b_ids+[eos],'blend50':a_ids+b_ids+[eos],'blend75':a_ids+b_ids+[eos]}.get(mode)
 alpha={'blend25':.25,'blend50':.5,'blend75':.75}.get(mode,0.)
 assert cols is not None
 expected=preW[:,cols].clone()
 for j,t in enumerate(cols):
  if t in b_ids and alpha:expected[:,j]=preW[:,t]+alpha*(postW[:,t]-preW[:,t])
 with torch.no_grad():
  l.w_projector[:,cols]=expected
 actualW=l.w_projector.detach().clone();before=owner();d2=durable()
 assert before['clock']==pin['clock'] and phys()==p0 and {k:v for k,v in ds.items()if k!='W'}=={k:v for k,v in d2.items()if k!='W'}
 mask=torch.ones(len(ids),dtype=torch.bool)
 if cols is not None:
  mask[cols]=False
  assert torch.equal(actualW[:,mask],postW[:,mask]) and torch.equal(actualW[:,cols],expected)
 else:assert torch.equal(actualW,preW)
 emit({'stage':'W_intervention','label':label,'mode':mode,'before':pin,'after':before,'durable_before':ds,'durable_after':d2,'columns':cols,'old_W_sha':sha(preW),'new_delta_fraction':alpha,'qualified':True})
 alt=eval_cases(label,items)
 assert owner()==before and durable()==d2
 for stock,changed in zip(br,alt):
  assert stock['case_id']==changed['case_id']
  x,y=stock['distributions'][0],changed['distributions'][0]
  q=torch.tensor(x['read']['values'],dtype=postW.dtype);u=torch.tensor(y['read']['values'],dtype=postW.dtype)
  assert sha(q)==x['read']['sha'] and sha(u)==y['read']['sha']
  target=int(stock['target'])
  first=score_record(q,postW,target);actual=score_record(u,actualW,target)
  qualified=bool(x['eventful'] and y['eventful'] and first['score_sha']==x['score_sha'] and actual['score_sha']==y['score_sha'])
  emit({'stage':'W_cross','label':label,'mode':mode,'case':stock['case_id'],'qualified':qualified,'stock_event':x['eventful'],'alternative_event':y['eventful'],'read_exact':x['read']['sha']==y['read']['sha'],'read_l2':float((q-u).norm()),
    'stock_physical':first if qualified else None,'alternative_physical':actual if qualified else None,
    'detached_stock_read_alt_W':score_record(q,actualW,target) if qualified else None,
    'detached_alt_read_stock_W':score_record(u,postW,target) if qualified else None})
 c.load_runtime_state(snap,remove_missing_attributes=True);l=c.spiking_language_loop;r=c.dendritic_plateau_readout
 random.setstate(rng[0]);np.random.set_state(rng[1]);torch.set_rng_state(rng[2])
 assert owner()==pin and durable()==ds and phys()==p0
 emit({'stage':'W_restore','label':label,'mode':mode,'owner':pin,'exact':True})
 return alt
a_ids=sorted({x.target for x in cases if x.family=='A' and x.split=='train'})
b_ids=sorted({x.target for x in cases if x.family=='B' and x.split=='train'})
assert len(a_ids)==len(b_ids)==2 and not set(a_ids)&set(b_ids)
try:
 emit({'stage':'start','source_commit':'a352312e1feddc8a0db04be4af42655a156bafc4','runtime':runtime_source_sha256(),'torch':torch.__version__,'panel':a.panel,'order':a.order,'seed':a.seed,'cohort_seeds':[1913,1921,1961],'reverse':a.reverse,'requested_arms':a.arms,'schedule':a.schedule,'cohort_panels':list(palettes),'cases':[dataclasses.asdict(x)|{'ids':c.encode_text(x.prompt),'pieces':[c.decode_token(t) for t in c.encode_text(x.prompt)]} for x in cases],'owner':owner(),'fixed_training_waves':3,'each_training_repetitions':3,'train_modules':['spiking','dendritic','hippocampus'],'quiet':0,'stock_recovery':1,'release':True})
 baseline=eval_cases('initial',cases)
 c0=conditional('initial_conditional',cases,baseline)
 for i in range(1,4):
  train(i)
  # A120/A240 diagnostic evaluations omitted; A360 and preB gates preserved.
 if not c.chemistry.is_awake:
  emit({'stage':'summary','status':'abstain_not_awake'});raise SystemExit(0)
 final=eval_cases('after_A360',cases)
 ca=conditional('after_A360_conditional',cases,final)
 held_initial={x['case_id'] for x in c0 if x['family']=='A' and x['split']=='heldout' and x['exact_eos']}
 held_final={x['case_id'] for x in ca if x['family']=='A' and x['split']=='heldout' and x['exact_eos']}
 gate=len(c0)==16 and len(ca)==16 and metrics(ca)['A']['exact']==8 and bool(held_final-held_initial)
 emit({'stage':'A_gate','passed':gate,'stock':metrics(final),'conditional':metrics(ca),'new_A_heldout':sorted(held_final-held_initial),'owner':owner(),'policy':'stock_then_quiet2_only_no_first_event'})
 b_endpoints={}
 if gate:
  preB=owner();preW=l.w_projector.detach().clone()
  assert sha(preW)==preB['W']
  repeat=eval_cases('preB_repeat',cases)
  assert repeat==final and owner()==preB
  emit({'stage':'same_owner_gate','owner':preB,'raw_exact':len(repeat),'exact':True})
  for wave_idx in (4,5,6):
   train(wave_idx,'B')
   if not c.chemistry.is_awake:
    emit({'stage':'B_abstain','reason':'not_awake','wave':wave_idx});break
   dose=(wave_idx-3)*120
   br=eval_cases(f'after_B{dose}',cases)
   qr=conditional(f'after_B{dose}_conditional',cases,br)
   b_endpoints[str(dose)]={'stock':metrics(br),'conditional':metrics(qr)}
   if dose==360:
    # Fit only the train prompt-selected CA3 pole provenance, not heldout outcomes.
    from collections import defaultdict
    families=defaultdict(set)
    for row in br:
     if row['split']!='train':continue
     for i in row['prep'][0]['selected_ids']:families[i].add(row['family'])
    mapped={i:next(iter(fs)) for i,fs in families.items() if len(fs)==1}
    selected=[]
    for row in br:
     # Actual stock scout prep IDs; no target, output, or split used for gating.
     ids_seen=row['prep'][0]['selected_ids']
     f={mapped.get(i)for i in ids_seen}
     selected.append(f=={'A'})
    n=sum(selected)
    # Matched count, fixed RNG keyed solely to diagnostic seed; no outcome used.
    perm=random.Random(a.seed+27183).sample(range(len(cases)),n)
    sham=[i in perm for i in range(len(cases))]
    emit({'stage':'route_fit','mapping':mapped,'native_scout_ids':[row['prep'][0]['selected_ids'] for row in br],
          'route':selected,'sham':sham,'qualified_train_rows':8,'fit_scope':'train_only_postB360'})
    for label,flags in [('provenance',selected),('sham',sham)]:
     subset=[case for case,flag in zip(cases,flags)if flag]
     subset_rows=[row for row,flag in zip(br,flags)if flag]
     if subset:
      wr=cross_w(f'after_B360_W_{label}',subset_rows,'all-five',preW,subset)
     else:wr=[]
     # Two-pass transaction: passthrough stock is real earlier same-owner scout,
     # patched subset is real restored physical read; not one continuous rollout.
     rr={row['case_id']:row for row in wr}
     chosen=[rr.get(row['case_id'],row) for row in br]
     assert all(x['prep'][0]['selected_ids']==y['prep'][0]['selected_ids'] for x,y in zip(subset_rows,wr))
     emit({'stage':'routed_policy','name':label,'count':len(subset),'selected_cases':[x.key for x in subset],
       'metrics':metrics(chosen),'selected_receipts':[{'case':x['case_id'],'receipt':x['observed_receipt_sha256'],'patch':x['case_id']in rr,'exact':x['exact_eos']}for x in chosen]})
     b_endpoints[str(dose)][label]=metrics(chosen)

 else:
  emit({'stage':'B_abstain','reason':'strict_conditional_A_gate_failed'})
 emit({'stage':'summary','status':'complete','owner':owner(),'initial':metrics(baseline),'initial_conditional':metrics(c0),'A_stock':metrics(final),'A_conditional':metrics(ca),'A_gate':gate,'B':b_endpoints,'B_abstained':not gate})
finally:c.close()
