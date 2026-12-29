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
p=argparse.ArgumentParser();p.add_argument('--address-mode',choices=('stock','keep','mixed','ordered'),required=True);p.add_argument('--assets',type=Path,required=True);p.add_argument('--seed',type=int,choices=(2203,2213),required=True);p.add_argument('--panel',choices=('short','long_fragment'),required=True);p.add_argument('--arms',nargs='+',choices=('control','cue-off'),default=['control','cue-off']);p.add_argument('--reverse',action='store_true');p.add_argument('--schedule',choices=('balanced','mirrored','blocked'),default='balanced');p.add_argument('--order',choices=('reverse_colors','balanced_colors'),required=True);a=p.parse_args()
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
# Two-event transfer chain: reverse event chronology with the same token bag.
names,objs={2203:(('Alice','Bob'),('book','pen')),2213:(('David','Mary'),('lamp','bowl'))}[a.seed]
pred='first-last'
cases=[]
for i,obj in enumerate(objs):
 split='train'if i==0 else 'heldout'
 for ask in (0,1):
  order='first'if ask==0 else 'last'
  for ass in (0,1):
   lhs,rhs=names if ass==0 else names[::-1]
   answer=(rhs,lhs)[ask];target=c.encode_text(answer);assert len(target)==1
   event=f'{lhs} handed {rhs} the {obj} and {rhs} handed {lhs} the {obj}. '
   primary=event+f'Who received the {obj} {order}?'
   alternate=event+f'Who was the {order} receiver of the {obj}?'
   cases.append(Case(f'A-{split}-{i}-{ask}-{answer}','A',split,'primary',primary,target[0],answer,f'A-{split}-{i}-{ask}',ass,ask))
   cases.append(Case(f'B-heldout-{i}-{ask}-{answer}','B','heldout','paraphrase',alternate,target[0],answer,f'B-heldout-{i}-{ask}',ass,ask))
cases.sort(key=lambda x:(x.family!='A',x.split!='train',x.pair,x.color))
assert len(cases)==16 and len({tuple(c.encode_text(x.prompt))for x in cases})==16
assert a.order=='balanced_colors' and a.schedule=='balanced' and not a.reverse
assert c.learning_enabled and c.life.learning_enabled and l.learning_enabled and not c.life.cfg.language_full_window and not getattr(c,'ca3_fragment_address',False)
# Source-qualified same-owner native dedup intervention. Training and
# original stock panels unchanged. Only evaluate actual observed distinct
# primary pole retrievals suppressed by dense >.88 criterion.
import os
from ziwago.cognition.language.query_preparation import _ordered_bind
from torch.nn.functional import normalize
train_policy=os.environ['LANE1_CHRONO_TRAIN'];assert train_policy in ('fixed','mixed','blocked');arm='opposite';train_plan=[];train_cursor=0;original_decoder=Flat._decoder_query
last_aggregation=None;last_dedup=None;last_ordinal=None
online_select_receipts=[];online_aggregation_receipts=[];observing_train=False
# Source question contrast only, learned from actual train pairs with same event.
trainitems=[z for z in cases if z.split=='train'];assert len(trainitems)==4
ord_pairs=[];boundary=[]
for ass in (0,1):
 rr=sorted([z for z in trainitems if z.assignment==ass],key=lambda z:z.role);assert len(rr)==2
 xx,yy=[c.encode_text(z.prompt)for z in rr];prefix=c.encode_text(rr[0].prompt.split('. ')[0]+'.');nr=len(prefix);assert xx[:nr]==yy[:nr]==prefix and len(xx)==len(yy)
 diff=[(a,b)for a,b in zip(xx[nr:],yy[nr:])if a!=b];assert len(diff)==1;ord_pairs.append(diff[0]);boundary.append(prefix[-1])
assert ord_pairs[0]==ord_pairs[1] and boundary[0]==boundary[1];qfirst,qlast=ord_pairs[0];boundary_id=boundary[0]
source_ordinal={'ids':[qfirst,qlast],'boundary_id':boundary_id,'train_inputs':[c.encode_text(z.prompt)for z in trainitems]}
base_prepare=c._prepare_language_query
@functools.wraps(base_prepare)
def ordinal_prepare(prompt,q,*args,**kw):
 global last_ordinal,arm,train_cursor
 seq=c.encode_text(prompt)
 if observing_train:
  assert train_cursor<len(train_plan) and seq==train_plan[train_cursor][0]
  arm=train_plan[train_cursor][1];train_cursor+=1
 ends=[i for i,t in enumerate(seq)if t==boundary_id];last_ordinal=None
 if len(ends)==1:
  contrast=[t for t in seq[ends[0]+1:]if t in (qfirst,qlast)]
  if len(contrast)==1:last_ordinal={'index':0 if contrast[0]==qfirst else 1,'source_token':contrast[0],'prompt_sha':sha(seq)}
 return base_prepare(prompt,q,*args,**kw)
c._prepare_language_query=ordinal_prepare

def decoder(q,poles):
 global last_aggregation
 stock=original_decoder(q,poles)
 ph=[sha(p)for p in poles];last_aggregation={'n':len(poles),'arm':arm,'stock_sha':sha(stock),'actual_sha':sha(stock),'selected':ph,'ordinal':copy.deepcopy(last_ordinal),'focus_qualified':False}
 out=stock
 if len(poles)==2 and last_ordinal is not None and last_dedup and last_dedup['supported']and ph==last_dedup['source_hashes']:
  idx=last_ordinal['index'];w=[.5,.5]
  if arm=='focus':w[idx]=.75;w[1-idx]=.25
  if arm=='opposite':w[idx]=.25;w[1-idx]=.75
  # Same two native source events physically admitted, only source-weighted decoder query.
  unit=[normalize(p.to(q),dim=0)for p in poles];local=normalize(w[0]*unit[0]+w[1]*unit[1],dim=0)
  out=stock if arm=='equal' else normalize(stock+.5*local,dim=0)
  last_aggregation.update(actual_sha=sha(out),source_order=ph,residual_sha=sha(local),focus_qualified=True,weights=w)
 if observing_train and sys._getframe(1).f_code.co_name=='_train_wave_with_neuromodulator_reward':
  online_aggregation_receipts.append({'clock':int(c.chemistry.tick),**copy.deepcopy(last_aggregation)})
 return out
Flat._decoder_query=staticmethod(decoder)
original_select=c.compute_clause_attractor_poles
@functools.wraps(original_select)
def select(*args,**kw):
 global last_dedup
 last_dedup=None
 if arm=='stock':return original_select(*args,**kw)
 original_cleanup=r.clean_up_stimulus_in_ca3_attractor;observed=[]
 @functools.wraps(original_cleanup)
 def capture(q,*args,**kw):
  caller=sys._getframe(1);out=original_cleanup(q,*args,**kw)
  if caller.f_code.co_name=='compute_clause_attractor_poles' and 5490<=caller.f_lineno<5530 and 'cl_ids'in caller.f_locals:
   pole,info=out;ss=kw.get('q_sdr2048')
   if info and info[0][0]>=.25 and torch.equal(pole,info[0][1])and isinstance(ss,torch.Tensor):
    matches=[i for i,v in enumerate(r.w_ca3_attractors)if torch.equal(v,pole)]
    if len(matches)==1:observed.append({'phase':int(caller.f_locals['tau_phase']),'index':matches[0],'pole':pole,'score':float(info[0][0]),'sdr':sha(ss)})
  return out
 with hook(r,'clean_up_stimulus_in_ca3_attractor',capture):out=original_select(*args,**kw)
 last_dedup={'arm':arm,'supported':False,'native_n':len(out),'primary_count':len(observed)}
 if len(out)!=1 or len(observed)!=2:return out
 a0,b0=sorted(observed,key=lambda z:z['phase'])
 cos=float(normalize(a0['pole'],dim=0)@normalize(b0['pole'],dim=0))
 if a0['phase']==b0['phase']or a0['index']==b0['index']or a0['sdr']==b0['sdr']or cos<=.88 or not any(torch.equal(out[0],z['pole'])for z in (a0,b0)):return out
 ordered=[a0,b0]
 expanded=[z['pole']for z in ordered];scores=[round(z['score'],4)for z in ordered]
 c._record_pole_telemetry_from_vectors(expanded,scores)
 last_dedup={'arm':arm,'supported':True,'native_n':1,'primary_count':2,'cosine':cos,'native_indices':[a0['index'],b0['index']],'used_indices':[z['index']for z in ordered],'source_sdr':[a0['sdr'],b0['sdr']],'source_hashes':[sha(p)for p in expanded],'scores':scores}
 return expanded
@functools.wraps(select)
def observed_select(*args,**kw):
 caller=sys._getframe(1);out=select(*args,**kw)
 if observing_train and caller.f_code.co_name=='_prepare_language_query':
  online_select_receipts.append({'clock':int(c.chemistry.tick),'n':len(out),'dedup':copy.deepcopy(last_dedup),'poles':[sha(p)for p in out]})
 return out
c.compute_clause_attractor_poles=observed_select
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
    caller=sys._getframe(1)
    if caller.f_code.co_name=='capture':caller=caller.f_back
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
    prep.append({'raw':tensor(q),'chosen':tensor(out[0]),'poles':[tensor(v) for v in out[1]],'selected_ids':list(c.last_selected_ca3_pole_indices),'resonances':list(c.last_selected_ca3_pole_resonances),'mode':kwargs.get('query_preparation_mode','native'),'dedup':copy.deepcopy(last_dedup)})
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
    distributions.append({'position':int(pos),'prefix':list(prefix),'query_sha':sha(q),'aggregation':copy.deepcopy(last_aggregation)if int(pos)==0 else None,'read':tensor(l.decoder_input(l.last_features)),'score_sha':sha(scores),'eventful':bool(l.last_spike_nonzero),'winner':int(scores.argmax()) if l.last_spike_nonzero else None,'visible_frames':[frame(t) for t in f.zone_event_frames],'zone_atp':c.chemistry.zone_atp.tolist(),'zone_ado':c.chemistry.zone_ado.tolist(),'zone_load':c.chemistry.zone_load.tolist()})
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
 global observing_train,train_plan,train_cursor
 online_select_receipts.clear();online_aggregation_receipts.clear()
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
 # Only actual source view repetition/wave chooses mode; no target or test fit.
 modes=('equal','focus','opposite') if a.seed==2203 else ('focus','equal','opposite')
 train_plan=[(c.encode_text(x.prompt),'opposite' if train_policy=='fixed'else modes[(wave-1)%3]if train_policy=='blocked'else modes[((wave-1)+i//4)%3])for i,x in enumerate(schedule)];train_cursor=0
 pairs=[TokenizedDialogPair('ask_to_test_ca3_source',c.encode_text(x.prompt),[x.target],1.,split='train')for x in schedule]
 od=c._language_token_distribution;ol=l.learn
 @functools.wraps(od)
 def dist(q,prefix,pos,*args,**kwargs):
  out=od(q,prefix,pos,*args,**kwargs);tokens,scores,f,_=out
  assert tokens==ids and torch.isfinite(scores).all()
  rows.append({'position':int(pos),'prefix':list(prefix),'eventful':bool(l.last_spike_nonzero),'dedup':copy.deepcopy(last_dedup)if int(pos)==0 else None,'aggregation':copy.deepcopy(last_aggregation)if int(pos)==0 else None,'score_sha':sha(scores),'frames':[frame(t) for t in f.zone_event_frames]})
  return out
 @functools.wraps(ol)
 def learn(out,target,*args,**kwargs):
  result=ol(out,target,*args,**kwargs);learns.append({'target':int(target),'updated':bool(result.get('updated')),'frames':[int(f.tick_id) for f in out.zone_event_frames]});return result
 modules=('spiking','dendritic','hippocampus')
 if family=='B' and policy.arm=='no-dendritic':modules=('spiking','hippocampus')
 if family=='B' and policy.arm=='no-hippo':modules=('spiking','dendritic')
 c.life.cfg.language_full_window=True;observing_train=True
 try:
  with hook(c,'_language_token_distribution',dist),hook(l,'learn',learn):
   result=c.train_wave_with_neuromodulator_reward(pairs,wave_idx=wave,training_modules=modules,mesh_recovery_extra_windows=0)
 finally:c.life.cfg.language_full_window=False;observing_train=False
 assert train_cursor==len(train_plan)==12;after=owner();emit({'stage':'train','arm':policy.arm,'family':family,'wave':wave,'order':a.order,'actual_schedule':[x.key for x in schedule],'training_modes':[m for _,m in train_plan],'train_policy':train_policy,'before':before,'after':after,'ticks':after['clock']-before['clock'],'scores':rows,'actual_train_select':list(online_select_receipts),'actual_train_aggregation':list(online_aggregation_receipts),'credits':learns,'declared_positions':24,'requested_modules':list(modules),'actual_modules':result.get('training_modules'),'receipt':{k:result.get(k) for k in ('pairs','tokens','tokens_trained','spiking_token_updates','spiking_mesh_winner_tokens','spiking_eventless_tokens','physiology_blocked_pairs')}})
 check_vocab(c,ids)
try:
 emit({'stage':'start','runtime':runtime_source_sha256(),'torch':torch.__version__,'seed':a.seed,'address_mode':a.address_mode,'aggregation_arm':arm,'train_policy':train_policy,'ordinal_source':source_ordinal,'predicate':pred,'objects':objs,
       'cases':[dataclasses.asdict(x)|{'ids':c.encode_text(x.prompt),'pieces':[c.decode_token(t)for t in c.encode_text(x.prompt)]}for x in cases],'owner':owner(),'fixed_training_waves':3,'each_training_repetitions':3,'training_modules':['spiking','dendritic','hippocampus']})
 baseline=eval_cases('initial',cases)
 for i in range(1,4):train(i)
 arm='opposite';final=eval_cases('after_A360',cases)
 # Historical opposite-trained native raw qualification; no exact independent full digest requirement (Stage66B provenance/cache).
 import gzip
 hist_root=Path(__file__).parent.parent/'architecture-chronological-ordinal-focus'
 hist=list(map(json.loads,gzip.open(hist_root/f'{a.seed}-opposite-results'/f'{a.seed}-opposite-main.jsonl.gz','rt')))
 assert arm=='opposite';fields=('decision_ids','full_rank','physical_ticks','exact_eos','finish_reason')
 hist_final=[z['row']for z in hist if z['stage']=='free'and z['label']=='after_A360'];assert len(hist_final)==len(final)==16
 raw=sum(all(x[k]==y[k]for k in fields)for x,y in zip(final,hist_final));emit({'stage':'historical_gate','exact':raw,'n':16,'W_exact':owner()['W']==hist[-1]['owner']['W'],'bank_exact':owner()['bank']==hist[-1]['owner']['bank'],'fixed_control':train_policy=='fixed'});assert train_policy!='fixed' or raw==16
 # Same owner at inference; switch source-values only, never W or target labels. Restore full owner per native panel.
 acquired=owner()
 for arm in ('equal','focus')if a.seed==2203 else ('focus','equal'):
  eval_cases('cross_'+arm,cases);assert owner()==acquired
 arm='opposite';again=eval_cases('cross_return',cases);assert owner()==acquired
 assert all(all(x[k]==y[k]for k in fields)for x,y in zip(final,again))

 def met(rows):
  return {f:{'exact':sum(x['family']==f and x['exact_eos'] for x in rows),'heldout':sum(x['family']==f and x['split']=='heldout' and x['exact_eos'] for x in rows),'available':sum(x['family']==f and x['full_rank'][0]['eventful']for x in rows)}for f in ('A','B')}
 emit({'stage':'summary','status':'complete','owner':owner(),'initial':met(baseline),'after_A360':met(final)})
finally:c.close()
