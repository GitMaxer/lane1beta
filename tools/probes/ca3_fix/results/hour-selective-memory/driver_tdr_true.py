"""Issue #22 8139879370: fixed fresh native A training + read-only CA3 source diagnostic."""
import argparse,copy,functools,dataclasses,json,random,sys,types
from pathlib import Path
from contextlib import contextmanager,ExitStack
import numpy as np
import local_drift_policy as policy
import torch
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat,ExternalEvaluationBackupCache
from ziwago.organism.trainer_handoff import data_sha256 as sha,runtime_source_sha256
from ziwago.cognition.language.parts.readout_math import ReadoutMath
from ziwago.app.data import TokenizedDialogPair
from tools.probes.native_full_vocab_retention import Case,free,check_vocab,digest,generation,rank_metrics
p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--seed',type=int,choices=(1883,),required=True);p.add_argument('--panel',choices=('short','long_fragment'),required=True);p.add_argument('--order',choices=('reverse_colors','balanced_colors'),required=True);a=p.parse_args()
torch.set_num_threads(1);random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed)
def emit(x):print(json.dumps(x,allow_nan=False),flush=True)
c=Flat(root=a.assets,workers=1,cpu_threads=1,seed=a.seed,cortical_shape=(4,256),speech_representation='coincidence',collect_telemetry=False)
ids=list(range(50257));l=c.spiking_language_loop;l.ensure_tokens(ids);check_vocab(c,ids);r=c.dendritic_plateau_readout
# Two panels crossed with both seeds; fixed before examining any outputs.
palettes={'short':(('tan','red'),('blue','pink')),'long_fragment':(('black','white'),('purple','orange'))}
objects={'short':{'A':(('hat','cup'),('jar','rug')),'B':(('pen','box'),('bag','mat'))},'long_fragment':{'A':(('xylophone','kaleidoscope'),('telescope','accordion')),'B':(('hippopotamus','caterpillar'),('typewriter','harmonica'))}}
cases=[]
for f,colors in zip(('A','B'),palettes[a.panel]):
 for split,objs in zip(('train','heldout'),objects[a.panel][f]):
  for i,obj in enumerate(objs):
   for color in colors:
    target=c.encode_text(color);assert len(target)==1,(color,target)
    prompt=(f'The {obj} is painted {color}. Report its color.' if i==0 else f'A {color} {obj} sits here. Name its color.')
    cases.append(Case(f'{f}-{split}-{i}-{color}',f,split,a.panel,prompt,target[0],color,f'{f}-{split}-{i}',-1,-1))
assert len(cases)==16 and len({tuple(c.encode_text(x.prompt)) for x in cases})==16
assert (a.seed,a.panel,a.order)==(1883,'short','balanced_colors')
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
def eval_cases(label,items):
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
   traces=[];windows=[];distributions=[];prep=[]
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
    out=od(q,prefix,pos,*args,**kwargs);tokens,scores,f,_=out
    assert tokens==ids and torch.isfinite(scores).all()
    if int(pos)==0:policy.observe(label,case.key,f,l)
    distributions.append({'position':int(pos),'prefix':list(prefix),'query_sha':sha(q),'read':tensor(l.decoder_input(l.last_features)),'score_sha':sha(scores),'eventful':bool(l.last_spike_nonzero),'winner':int(scores.argmax()) if l.last_spike_nonzero else None,'visible_frames':[frame(t) for t in f.zone_event_frames]})
    return out
   with ExitStack() as stack:
    for obj,name,fn in [(r,'clean_up_stimulus_in_ca3_attractor',clean),(c,'_prepare_language_query',prepare),(c.life,'present',present),(c,'_language_token_distribution',dist)]:
     stack.enter_context(hook(obj,name,fn))
    result=free(c,case,ids,cache,recovery=1,release=True,max_tokens=3)
   assert len(distributions)==len(result['full_rank']) and all(x['eventful']==y['eventful'] for x,y in zip(distributions,result['full_rank']))
   allrows.append(result|{'cleanup':traces,'prep':prep,'distributions':distributions,'physical_windows':windows})
   emit({'stage':'free','label':label,'arm':policy.arm,'case':case.key,'row':allrows[-1]})
 assert owner()==before
 emit({'stage':'restore','label':label,'arm':policy.arm,'owner':before,'n':len(items),'exact':True})
 return allrows
def probe_target_step(label):
 base_owner=owner()
 masks={'stock':{},'tdr-off':{},'basal-off':{'readout_basal':True},'core-off':{'readout_core':True},'bank-off':{'readout_bank':True},'basal-tdr-off':{'readout_basal':True},'readout-off':{'readout_basal':True,'readout_core':True,'readout_swr':True,'readout_bank':True}}
 with ExternalEvaluationBackupCache() as cache:
  for case in cases:
   records=[];od=c._language_token_distribution
   @functools.wraps(od)
   def capture(q,prefix,pos,*args,**kwargs):
    assert not records and prefix==[] and pos==0
    snap=c.export_runtime_state(reuse_tensors=True,versions={});qcopy=q.detach().clone();pin=sha({'q':qcopy,'snapshot':snap});ownerpin=owner()
    result=od(q,prefix,pos,*args,**kwargs)
    tokens,scores,f,_=result;actual=l.decoder_input(l.last_features).detach().clone()
    records.append({'snapshot':snap,'pin':pin,'owner':ownerpin,'q':qcopy,'args':args,'kwargs':dict(kwargs),'score_sha':sha(scores),'read_sha':sha(actual),'eventful':bool(l.last_spike_nonzero),'native_ticks':[int(x.tick_id)for x in f.zone_event_frames],'winner':int(scores.argmax())if l.last_spike_nonzero else None})
    return result
   with c.evaluation_context(external_backup_cache=cache):
    with hook(c,'_language_token_distribution',capture):
     gen=generation(c,case.prompt,recovery=1,release=True,max_tokens=1)
    assert len(records)==1
    rec=records[0];snap=rec['snapshot'];q=rec['q']
    if sha({'q':q,'snapshot':snap})!=rec['pin']:
     emit({'stage':'target_step_abstain','label':label,'case':case.key,'reason':'snapshot_pin_changed'})
     continue
    qualified=False
    for name,mask in masks.items():
     c.load_runtime_state(snap,remove_missing_attributes=True)
     # Export digest joins per-owner runtime and RNG; do not normalize differences.
     got=owner()
     if got!=rec['owner'] or not torch.equal(torch.get_rng_state(),snap['rng']['torch']):
      emit({'stage':'target_step_abstain','label':label,'case':case.key,'reason':'pretarget_restore_not_exact','arm_name':name})
      break
     kw=dict(rec['kwargs'])
     if mask:kw['ablation']=mask
     if name in ('tdr-off','basal-tdr-off'):kw['use_tdr']=False
     before=int(c.chemistry.tick)
     tokens,scores,f,_=od(q,[],0,*rec['args'],**kw)
     assert tokens==ids and torch.isfinite(scores).all()
     context=dict(c._last_mesh_context);assert context.get('mesh_decoder_vocabulary')==50257
     if name in ('tdr-off','basal-tdr-off'):assert context.get('tdr_context_candidates')==0 and context.get('tdr_norm')==0.0
     actual=l.decoder_input(l.last_features).detach().clone();eventful=bool(l.last_spike_nonzero)
     met=rank_metrics(scores,tokens,case.target,eventful=eventful,eos=c.eos_token_id)
     if name=='stock':
      qualified=sha(scores)==rec['score_sha'] and sha(actual)==rec['read_sha'] and eventful==rec['eventful'] and [int(x.tick_id)for x in f.zone_event_frames]==rec['native_ticks']
      if not qualified:
       emit({'stage':'target_step_abstain','label':label,'case':case.key,'reason':'stock_replay_not_exact'})
       break
     assert qualified
     emit({'stage':'target_step','label':label,'case':case.key,'family':case.family,'split':case.split,'arm_name':name,'pretarget_owner':got,'native_stock_score_sha':rec['score_sha'],'actual_score_sha':sha(scores),'actual_read_sha':sha(actual),'eventful':eventful,'metric':met,'context':{k:context.get(k)for k in ('readout_norm','tdr_norm','ca3_resonance','readout_context_candidates','tdr_context_candidates','mesh_decoder_vocabulary')},'physical_ticks':int(c.chemistry.tick)-before,'frames':[frame(x)for x in f.zone_event_frames]})
    del records[:];del rec,snap
   assert owner()==base_owner
  emit({'stage':'target_step_restore','label':label,'owner':base_owner,'exact':True})

def train(wave,family="A"):
 before=owner(); rows=[];learns=[]
 base=[x for x in cases if x.family==family and x.split=='train'];assert len(base)==4 and base[0].pair==base[1].pair and base[2].pair==base[3].pair
 schedule=[]
 for repetition in range(3):
  for j in range(2):
   pair=base[2*j:2*j+2]
   reverse=a.order=='reverse_colors' or (a.order=='balanced_colors' and ((wave-1)*3+repetition+j)%2==1)
   schedule.extend(pair[::-1] if reverse else pair)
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
 c.life.cfg.language_full_window=True
 try:
  with hook(c,'_language_token_distribution',dist),hook(l,'learn',learn):
   result=c.train_wave_with_neuromodulator_reward(pairs,wave_idx=wave,training_modules=('spiking','dendritic','hippocampus'),mesh_recovery_extra_windows=0)
 finally:c.life.cfg.language_full_window=False
 after=owner();emit({'stage':'train','arm':policy.arm,'family':family,'wave':wave,'order':a.order,'actual_schedule':[x.key for x in schedule],'before':before,'after':after,'ticks':after['clock']-before['clock'],'scores':rows,'credits':learns,'declared_positions':24,'receipt':{k:result.get(k) for k in ('pairs','tokens','tokens_trained','spiking_token_updates','spiking_mesh_winner_tokens','spiking_eventless_tokens','physiology_blocked_pairs')}})
 check_vocab(c,ids)
try:
 emit({'stage':'start','source_commit':'a352312e1feddc8a0db04be4af42655a156bafc4','runtime':runtime_source_sha256(),'torch':torch.__version__,'panel':a.panel,'order':a.order,'seed':a.seed,'cohort_seeds':[1883],'cohort_panels':list(palettes),'cases':[dataclasses.asdict(x)|{'ids':c.encode_text(x.prompt),'pieces':[c.decode_token(t) for t in c.encode_text(x.prompt)]} for x in cases],'owner':owner(),'fixed_training_waves':3,'each_training_repetitions':3,'train_modules':['spiking','dendritic','hippocampus'],'quiet':0,'stock_recovery':1,'release':True})
 baseline=eval_cases('initial',cases)
 for i in range(1,4):train(i)
 if not c.chemistry.is_awake:
  emit({'stage':'summary','status':'abstain_not_awake'});raise SystemExit(0)
 final=eval_cases('after_A360',cases)
 # Fixed strict A gate, assessed without modifying the owner. B only if all eight native A rows exact and newly acquired heldout.
 aok=sum(x['family']=='A' and x['exact_eos'] for x in final)
 held_initial={x['case_id'] for x in baseline if x['family']=='A' and x['split']=='heldout' and x['exact_eos']}
 held_final={x['case_id'] for x in final if x['family']=='A' and x['split']=='heldout' and x['exact_eos']}
 gate=aok==8 and bool(held_final-held_initial)
 emit({'stage':'A_gate','passed':gate,'A_exact':aok,'new_A_heldout':sorted(held_final-held_initial),'owner':owner()})
 b_endpoints={}
 if gate:
  pre_owner=owner();snapshot=c.export_runtime_state();preW=l.w_projector.detach().clone()
  original_rng=(random.getstate(),np.random.get_state(),torch.get_rng_state())
  policy.setup(preW,final)
  for arm in ('control',):
   policy.arm=arm;policy.select(arm)
   c.load_runtime_state(snapshot,remove_missing_attributes=True)
   l=c.spiking_language_loop;r=c.dendritic_plateau_readout
   random.setstate(original_rng[0]);np.random.set_state(original_rng[1]);torch.set_rng_state(original_rng[2])
   assert owner()==pre_owner
   repeat=eval_cases('preB_repeat',cases);assert repeat==final
   emit({'stage':'same_owner_gate','arm':arm,'owner':owner(),'exact_raw':len(repeat),'owner_exact':owner()==pre_owner})
   b_endpoints[arm]={}
   for wave_idx in (4,5,6):
    train(wave_idx,'B')
    if not c.chemistry.is_awake:
     emit({'stage':'B_abstain','arm':arm,'reason':'not_awake','wave':wave_idx});break
    dose=(wave_idx-3)*120
    br=eval_cases(f'after_B{dose}',cases)
    b_endpoints[arm][str(dose)]={'A_retained':sum(x['family']=='A' and x['exact_eos'] for x in br),'A_heldout_retained':sum(x['family']=='A' and x['split']=='heldout' and x['exact_eos']for x in br),'B_exact':sum(x['family']=='B' and x['exact_eos'] for x in br),'B_heldout_exact':sum(x['family']=='B' and x['split']=='heldout' and x['exact_eos']for x in br)}
    policy.cross(preW,l.w_projector,final,br,label=f'after_B{dose}',emit=emit)
    if dose==360:probe_target_step('B360')
   c.load_runtime_state(snapshot,remove_missing_attributes=True)
   l=c.spiking_language_loop;r=c.dendritic_plateau_readout
   assert owner()==pre_owner
   emit({'stage':'arm_restore','arm':arm,'exact':True,'owner':owner()})
  del snapshot,preW
 emit({'stage':'summary','status':'complete','owner':owner(),'A_initial_exact':sum(x['family']=='A' and x['exact_eos'] for x in baseline),'A_final_exact':aok,'A_heldout_exact':len(held_final),'B_before_training_exact':sum(x['family']=='B' and x['exact_eos'] for x in final),'A_gate':gate,'B_fixed_endpoints':b_endpoints})
finally:c.close()
