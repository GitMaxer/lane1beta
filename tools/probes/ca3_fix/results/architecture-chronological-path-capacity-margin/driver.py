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
arm=os.environ['LANE1_CHRONO_ARM'];assert arm in ('equal','focus','opposite');original_decoder=Flat._decoder_query
last_aggregation=None;last_dedup=None;last_ordinal=None
online_select_receipts=[];online_aggregation_receipts=[];motor_receipts=[];observing_train=False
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
 global last_ordinal
 seq=c.encode_text(prompt);ends=[i for i,t in enumerate(seq)if t==boundary_id];last_ordinal=None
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
  # Static readout aggregate equal across all arms; only actual physical
  # final motor prep has source ordinal condition.
  last_aggregation.update(actual_sha=sha(stock),source_order=ph,focus_qualified=True,weights=[.5,.5])
 if observing_train and sys._getframe(1).f_code.co_name=='_train_wave_with_neuromodulator_reward':
  online_aggregation_receipts.append({'clock':int(c.chemistry.tick),**copy.deepcopy(last_aggregation)})
 return out
Flat._decoder_query=staticmethod(decoder)
original_sequence=c._prepare_language_sequence
@functools.wraps(original_sequence)
def ordinal_motor(q_vec,clause_poles=None,*,fast=False,concepts=None,hippocampal_learning_override=None):
 poles=[q_vec]if clause_poles is None else list(clause_poles);ph=[sha(x)for x in poles]
 qualified=len(poles)==2 and last_ordinal is not None and last_dedup is not None and last_dedup['supported']and ph==last_dedup['source_hashes']
 name='_single_tick_cortical_step'if fast else '_cortical_step';old=getattr(c,name);calls=[]
 motor_index=len(poles)-1
 if qualified:
  motor_index=last_ordinal['index']if arm=='focus'else 1-last_ordinal['index']if arm=='opposite'else len(poles)-1
 expected=normalize(torch.roll(poles[-1],1,dims=-1),dim=-1)
 chosen=normalize(torch.roll(poles[motor_index],1,dims=-1),dim=-1)
 @functools.wraps(old)
 def observed(x,*args,**kw):
  i=len(calls);original_sha=sha(x);is_motor=i==len(poles)
  # Native first/second chronological events unchanged; intercept exact
  # caller-qualified final motor pulse and retain same count/budget.
  if is_motor:
   assert torch.equal(x,expected) or torch.allclose(x,expected,rtol=0.,atol=1e-7)
   if qualified and arm!='equal':x=chosen
  else:assert i<len(poles) and sha(x)==ph[i]
  before=int(c.chemistry.tick);out=old(x,*args,**kw)
  calls.append({'i':i,'motor':is_motor,'original_sha':original_sha,'actual_sha':sha(x),'before':before,'after':int(c.chemistry.tick),'active':list(out.active_expert_names)})
  return out
 with hook(c,name,observed):r0=original_sequence(q_vec,clause_poles,fast=fast,concepts=concepts,hippocampal_learning_override=hippocampal_learning_override)
 assert len(calls)==len(poles)+1
 motor_receipts.append({'qualified':qualified,'arm':arm,'ordinal':copy.deepcopy(last_ordinal),'poles':ph,'motor_source_index':motor_index,'native_motor_index':len(poles)-1,'calls':calls,'fast':fast})
 return r0
c._prepare_language_sequence=ordinal_motor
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
train_reads=[];code_ids=sorted({z.target for z in cases if z.split=='train'})+[c.eos_token_id];assert len(set(code_ids))==3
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
   motor_receipts.clear();traces=[];windows=[];distributions=[];prep=[];neural=[];phase={"position":None}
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
    if int(pos)==0 and label=='after_A360' and case.split=='train':
     read=l.decoder_input(l.last_features).detach();W=l.w_projector;predscore=(read.to(W)@W).to(scores);cols=[l.token_to_col[t]for t in code_ids];assert [tokens[i]for i in cols]==code_ids
     excluded=set(cols);other=scores.detach().clone();other[cols]=-torch.inf
     rec={'case':case.key,'target':case.target,'actor_ids':code_ids[:-1],'read':read.cpu().flatten().tolist(),'feature_sha':sha(read),'known_scores':[float(scores[i])for i in cols],'max_other':float(other.max()),'full_dot_error':float((predscore-scores).abs().max()),'eventful':bool(l.last_spike_nonzero)}
     train_reads.append(rec);emit({'stage':'train_free_read',**rec})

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
   allrows.append(result|{'cleanup':traces,'prep':prep,'distributions':distributions,'physical_windows':windows,'neural':neural,'release':release,'motor_receipts':copy.deepcopy(motor_receipts)})
   emit({'stage':'free','label':label,'arm':policy.arm,'case':case.key,'row':allrows[-1]})
 assert owner()==before
 emit({'stage':'restore','label':label,'arm':policy.arm,'owner':before,'n':len(items),'exact':True})
 return allrows
def train(wave,family="A"):
 global observing_train
 online_select_receipts.clear();online_aggregation_receipts.clear();motor_receipts.clear()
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
 after=owner();emit({'stage':'train','arm':policy.arm,'family':family,'wave':wave,'order':a.order,'actual_schedule':[x.key for x in schedule],'before':before,'after':after,'ticks':after['clock']-before['clock'],'scores':rows,'actual_train_select':list(online_select_receipts),'actual_train_aggregation':list(online_aggregation_receipts),'actual_motor':copy.deepcopy(motor_receipts),'credits':learns,'declared_positions':24,'requested_modules':list(modules),'actual_modules':result.get('training_modules'),'receipt':{k:result.get(k) for k in ('pairs','tokens','tokens_trained','spiking_token_updates','spiking_mesh_winner_tokens','spiking_eventless_tokens','physiology_blocked_pairs')}})
 check_vocab(c,ids)
try:
 emit({'stage':'start','runtime':runtime_source_sha256(),'torch':torch.__version__,'seed':a.seed,'address_mode':a.address_mode,'aggregation_arm':arm,'ordinal_source':source_ordinal,'predicate':pred,'objects':objs,
       'cases':[dataclasses.asdict(x)|{'ids':c.encode_text(x.prompt),'pieces':[c.decode_token(t)for t in c.encode_text(x.prompt)]}for x in cases],'owner':owner(),'fixed_training_waves':3,'each_training_repetitions':3,'training_modules':['spiking','dendritic','hippocampus']})
 baseline=eval_cases('initial',cases)
 for i in range(1,4):train(i)
 final=eval_cases('after_A360',cases)
 def met(rows):
  return {f:{'exact':sum(x['family']==f and x['exact_eos'] for x in rows),'heldout':sum(x['family']==f and x['split']=='heldout' and x['exact_eos'] for x in rows),'available':sum(x['family']==f and x['full_rank'][0]['eventful']for x in rows)}for f in ('A','B')}

 import gzip
 tag=f'{a.seed}-{arm}'
 hist=list(map(json.loads,gzip.open(Path(__file__).parent.parent/'architecture-chronological-ordinal-motor'/f'{tag}-results'/f'{tag}-main.jsonl.gz','rt')))
 fields=('decision_ids','full_rank','physical_ticks','exact_eos','finish_reason')
 hi=[z['row']for z in hist if z['stage']=='free'and z['label']=='initial'];hf=[z['row']for z in hist if z['stage']=='free'and z['label']=='after_A360']
 def parity(x,y):return sum(u['case_id']==v['case_id'] and all(u[k]==v[k]for k in fields)for u,v in zip(x,y))
 gate={'raw_initial':parity(baseline,hi),'raw_final':parity(final,hf),'W_exact':owner()['W']==hist[-1]['owner']['W'],'bank_exact':owner()['bank']==hist[-1]['owner']['bank'],'clock_exact':owner()['clock']==hist[-1]['owner']['clock']}
 emit({'stage':'historical_gate',**gate});assert gate['raw_initial']==gate['raw_final']==16 and all(gate[k]for k in ('W_exact','bank_exact','clock_exact'))
 stops=[];pin=owner()
 for case in [z for z in cases if z.split=='train']:
  original=c._language_token_distribution;observed=[]
  @functools.wraps(original)
  def capture(q,prefix,pos,*args,**kw):
   out=original(q,prefix,pos,*args,**kw)
   if int(pos)==1:
    tokens,score,f0,_=out;assert tokens==ids and list(prefix)==[case.target];read=l.decoder_input(l.last_features).detach();W=l.w_projector;predscore=(read.to(W)@W).to(score);event=bool(l.last_spike_nonzero);ixs=[l.token_to_col[t]for t in code_ids];others=score.detach().clone();others[ixs]=-torch.inf;observed.append({'case':case.key+'-STOP','target':c.eos_token_id,'known_ids':code_ids,'known_scores':[float(score[i])for i in ixs],'max_other_score':float(others.max()),'eventful':event,'feature':read.cpu().flatten().tolist(),'feature_sha':sha(read),'dot_error':float((predscore-score).abs().max()),'winner':int(tokens[int(score.argmax())])if event else None})
   return out
  with hook(c,'_language_token_distribution',capture):
   ret=c.teacher_forced_likelihood(case.prompt,case.color,native_trace_diagnostics=True)
  assert owner()==pin;emit({'stage':'teacher_stop','case':case.key,'rows':observed,'physical_ticks':ret.get('measured_physical_ticks',0),'exact_owner':True});stops.extend(observed)

 qualified=len(train_reads)==len(stops)==4 and all(x['eventful']and x['full_dot_error']<1e-5 for x in train_reads) and all(x['eventful']and x['dot_error']<1e-5 for x in stops)
 if not qualified:emit({'stage':'fit_gate','qualified':False,'reason':'missing_native_train_or_STOP'})
 else:
  import importlib.util
  spec=importlib.util.spec_from_file_location('lane1_joint_margin',Path(__file__).with_name('train_only_inequality.py'));solver=importlib.util.module_from_spec(spec);spec.loader.exec_module(solver)
  ix_cols=[l.token_to_col[t]for t in code_ids];idx=torch.tensor(ix_cols,dtype=torch.long,device=l.w_projector.device);oldW=l.w_projector.index_select(1,idx).detach().clone();caps=.75*oldW.double().norm(dim=0)
  first=[{'case':z['case'],'target':z['target'],'known_ids':code_ids,'known_scores':z['known_scores'],'max_other_score':z['max_other'],'feature':z['read']}for z in train_reads]
  samples=first+stops;C=torch.tensor([z['feature']for z in samples],dtype=torch.float64)
  D,gate=solver.solve(first,stops,caps.tolist(),margin=.10);delta=torch.tensor(D,dtype=torch.float64)
  emit({'stage':'fit_gate','qualified':True,'margin_gate':gate,'teacher_STOP_correct':sum(z['winner']==c.eos_token_id for z in stops)})
  if gate['bounded']['qualified']:
   choices=[('capacity_margin',delta)]
   gen=torch.Generator().manual_seed(93821);_,sv,V=torch.linalg.svd(C,full_matrices=False);rk=int((sv>max(C.shape)*torch.finfo(sv.dtype).eps*sv.max()).sum());Q=V[:rk];sh=[]
   for ix in range(len(code_ids)):
    v=torch.randn(C.shape[1],dtype=torch.float64,generator=gen);v=v-Q.T@(Q@v);sh.append(v/max(float(v.norm()),1e-12)*float(delta[:,ix].norm()))
   choices.append(('norm_sham',torch.stack(sh,dim=1)))
   noW=digest(c,omit_W=True);mask=[j for j in range(l.w_projector.shape[1])if j not in set(ix_cols)];otherW=sha(l.w_projector[:,mask])
   for mode,dd in choices:
    newW=oldW+dd.to(oldW);actual=(newW-oldW).double();scores=C@actual;margins=[]
    for ii,z in enumerate(samples):
     k=code_ids.index(z['target']);ss=torch.tensor(z['known_scores'],dtype=torch.float64)+scores[ii];margins.append(float(ss[k])-max(z['max_other_score'],max(float(ss[j])for j in range(len(code_ids))if j!=k)))
    if mode=='capacity_margin':assert min(margins[:4])>=.10-1e-5 and float(scores[4:].abs().max())<1e-5 and bool((actual.norm(dim=0)<=caps+1e-6).all())
    emit({'stage':'fit','mode':mode,'actual_norms':actual.norm(dim=0).tolist(),'actual_continue_margins':margins[:4],'actual_STOP_margins':margins[4:],'actual_STOP_score_delta_max':float(scores[4:].abs().max()),'delta_sha':sha(actual)})
    try:
     with torch.no_grad():l.w_projector.index_copy_(1,idx,newW)
     assert digest(c,omit_W=True)==noW and sha(l.w_projector[:,mask])==otherW
     eval_cases('fit_'+mode,cases)
     # Re-measure real teacher STOP after fit, no teacher labels in free read.
     installed=owner()
     for case in [z for z in cases if z.split=='train']:
      original=c._language_token_distribution;observed=[]
      @functools.wraps(original)
      def capture_after(q,prefix,pos,*args,**kw):
       out=original(q,prefix,pos,*args,**kw)
       if int(pos)==1:
        tokens,score,f0,_=out;assert tokens==ids and list(prefix)==[case.target];read=l.decoder_input(l.last_features).detach();W=l.w_projector;predscore=(read.to(W)@W).to(score);event=bool(l.last_spike_nonzero);e=l.token_to_col[c.eos_token_id];other=score.detach().clone();other[e]=-torch.inf;observed.append({'eventful':event,'feature_sha':sha(read),'dot_error':float((predscore-score).abs().max()),'winner':int(tokens[int(score.argmax())])if event else None,'EOS_margin':float(score[e]-other.max())if event else None})
       return out
      with hook(c,'_language_token_distribution',capture_after):ret=c.teacher_forced_likelihood(case.prompt,case.color,native_trace_diagnostics=True)
      assert owner()==installed;emit({'stage':'teacher_stop_after','mode':mode,'case':case.key,'rows':observed,'physical_ticks':ret.get('measured_physical_ticks',0),'exact_owner':True})
    finally:
     with torch.no_grad():l.w_projector.index_copy_(1,idx,oldW)
    assert owner()==pin;emit({'stage':'W_restore','mode':mode,'exact':True})
 emit({'stage':'summary','status':'complete','owner':owner(),'initial':met(baseline),'after_A360':met(final)})
finally:c.close()
