"""Fresh actual relational receiver pointer; output codes intentionally unrelated to source tokens."""
import argparse,dataclasses,functools,json,random
from pathlib import Path
import numpy as np,torch
from torch.nn.functional import normalize
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat,ExternalEvaluationBackupCache
from ziwago.organism.trainer_handoff import data_sha256 as sha,runtime_source_sha256
from ziwago.cognition.language import query_preparation as qp
from ziwago.app.data import TokenizedDialogPair
from tools.probes.native_full_vocab_retention import Case,free,check_vocab,digest
p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--seed',type=int,choices=(2391,2393),required=True);p.add_argument('--arm',choices=('neutral','true','swapped'),required=True);a=p.parse_args()
torch.set_num_threads(1);random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed)
def emit(x):print(json.dumps(x,allow_nan=False),flush=True)
c=Flat(root=a.assets,workers=1,cpu_threads=1,seed=a.seed,cortical_shape=(4,256),speech_representation='coincidence',collect_telemetry=False)
ids=list(range(50257));l=c.spiking_language_loop;l.ensure_tokens(ids);check_vocab(c,ids)
names,objs,codes={2391:(('Emma','Jack'),('hat','cup'),('red','blue')),2393:(('Anna','Tom'),('bell','key'),('tan','pink'))}[a.seed]
def prompt(lhs,rhs,obj,ordinal,view):
 event=f'{lhs} handed {rhs} the {obj} and {rhs} handed {lhs} the {obj}. '
 return event+(f'Who received the {obj} {ordinal}?'if view==0 else f'Who was the {ordinal} receiver of the {obj}?')
cases=[]
for i,obj in enumerate(objs):
 for view in (0,1):
  for order,ordinal in enumerate(('first','last')):
   for ass in (0,1):
    lhs,rhs=names if ass==0 else names[::-1];recipient=(rhs,lhs)[order];answer=codes[names.index(recipient)];target=c.encode_text(answer);assert len(target)==1
    split='train'if i==0 and view==0 else 'heldout';family='A'if view==0 else 'B';key=f'{family}-{split}-{i}-{order}-{ass}';pair=f'{family}-{i}-{order}'
    cases.append(Case(key,family,split,'canonical'if view==0 else 'paraphrase',prompt(lhs,rhs,obj,ordinal,view),target[0],answer,pair,ass,order))
cases.sort(key=lambda z:(z.split!='train',z.family,z.pair,z.assignment));assert len(cases)==16 and sum(z.split=='train'for z in cases)==4
# Source-only exact fixed-width role anchor calibration on independent surface names.
# Change each source filler independently to infer slots; no output colors or labels used.
cal=('John','Mary','book');alt=('David','Alice','pen');frames=[]
for view in (0,1):
 for ordinal_index,ordinal in enumerate(('first','last')):
  orig=c.encode_text(prompt(*cal,ordinal,view));vary=[]
  for j in range(3):
   args=list(cal);args[j]=alt[j];q=c.encode_text(prompt(*args,ordinal,view));assert len(q)==len(orig)
   vary.append([i for i,(x,y)in enumerate(zip(orig,q))if x!=y])
  assert all(vary) and len(vary[0])==len(vary[1])==2 and len(set(sum(vary,[])))==len(sum(vary,[]))
  receiver_sites=[vary[1][0],vary[0][-1]]
  # Independent source contract: same two actor spans repeated in event,
  # exactly one first/last receiver site; actor tokens read from actual source.
  slots=set(sum(vary,[]));frame={'view':view,'ordinal':ordinal_index,'reference':[None if i in slots else t for i,t in enumerate(orig)],'actor_sites':vary[:2],'object_sites':vary[2],'receiver_sites':receiver_sites,'calibration_ids':orig}
  frames.append(frame)
def match(seq):
 hits=[]
 for f in frames:
  ref=f['reference']
  if len(seq)!=len(ref)or not all(t is None or t==seq[i]for i,t in enumerate(ref)):continue
  # The same roles appear twice; normalize token text, not raw token IDs (leading-space variant).
  x=[c.decode_token(seq[i]).strip().lower()for i in f['actor_sites'][0]];y=[c.decode_token(seq[i]).strip().lower()for i in f['actor_sites'][1]]
  o=[c.decode_token(seq[i]).strip().lower()for i in f['object_sites']]
  if len(set(x))!=1 or len(set(y))!=1 or x[0]==y[0]or len(set(o))!=1:continue
  hits.append((f,seq[f['receiver_sites'][f['ordinal']]],seq[f['receiver_sites'][1-f['ordinal']]]))
 return hits[0]if len(hits)==1 else None
for z in cases:assert match(c.encode_text(z.prompt)) is not None,z.key
# Do not train any semantic parser against response tokens: calibration only source text.
preflight=[prompt(names[0],names[0],objs[0],'first',0),f'{names[0]} kept the {objs[0]}. Who received it?']
assert all(match(c.encode_text(x))is None for x in preflight)
code_ids={z.target for z in cases};assert len(code_ids)==2 and all(not code_ids.intersection(c.encode_text(z.prompt))for z in cases)
mods=[];preps=[]
native_prepare=c._prepare_language_query
@functools.wraps(native_prepare)
def prepare(prompt,q,*args,**kwargs):
 kwargs['query_preparation_mode']='consistent';out=native_prepare(prompt,q,*args,**kwargs);preps.append({'raw_sha':sha(q),'chosen_sha':sha(out[0]),'poles':[sha(v)for v in out[1]],'clock':int(c.chemistry.tick)});return out
c._prepare_language_query=prepare
original_residual=qp.prepare_ordered_residual_input
@functools.wraps(original_residual)
def pointer(core,prompt,native,**kw):
 raw,r=original_residual(core,prompt,native,**kw);m=match(r['sensory_ids']);new=raw;selected=None
 if m is not None:
  f,receiver,opposite=m
  # actual source token pointer; code response IDs never used in this function
  selected=receiver if a.arm=='true'else opposite if a.arm=='swapped'else None
  if selected is not None:
   rv=normalize(core.get_vec64(selected).to(raw),dim=0);new=normalize(raw+.5*rv,dim=0)
 r['ordered_input']=new.detach().cpu().numpy().copy()
 mods.append({'qualified':m is not None,'source_ids':r['sensory_ids'],'source_receiver':m[1]if m else None,'other_receiver':m[2]if m else None,'selected':selected,'raw_sha':sha(raw),'new_sha':sha(new)})
 return new,r
qp.prepare_ordered_residual_input=pointer
og=c.pure_neural_generate_response
@functools.wraps(og)
def generate(*args,**kw):kw['query_preparation_mode']='consistent';return og(*args,**kw)
c.pure_neural_generate_response=generate
def owner():
 r=c.dendritic_plateau_readout
 return {'digest':digest(c),'clock':int(c.chemistry.tick),'W':sha(l.w_projector),'bank':sha((r.w_ca3_attractors,r.w_ca3_sdr,r.w_ca3_salience,r.sdr_column_usage))}
train_reads=[];code_cols=sorted({z.target for z in cases if z.split=='train'})+[c.eos_token_id];assert len(set(code_cols))==3
def evaluate(label):
 pin=owner()
 with ExternalEvaluationBackupCache() as cache:
  for case in cases:
   assert owner()==pin;mods.clear();preps.clear();original=c._language_token_distribution;had='_language_token_distribution'in vars(c);old_attr=vars(c).get('_language_token_distribution');observed=[]
   @functools.wraps(original)
   def capture(q,prefix,pos,*args,**kw):
    out=original(q,prefix,pos,*args,**kw)
    if int(pos)==0 and label=='after_training'and case.split=='train':
     tokens,score,f0,_=out;assert tokens==ids;read=l.decoder_input(l.last_features).detach();W=l.w_projector;predscore=(read.to(W)@W).to(score);ixs=[l.token_to_col[t]for t in code_cols];other=score.detach().clone();other[ixs]=-torch.inf
     observed.append({'case':case.key,'target':case.target,'known_ids':code_cols,'known_scores':[float(score[i])for i in ixs],'max_other_score':float(other.max()),'eventful':bool(l.last_spike_nonzero),'feature':read.cpu().flatten().tolist(),'feature_sha':sha(read),'dot_error':float((predscore-score).abs().max()),'winner':int(tokens[int(score.argmax())])if l.last_spike_nonzero else None})
    return out
   c._language_token_distribution=capture
   try:r=free(c,case,ids,cache,recovery=1,release=True,max_tokens=3)
   finally:
    if had:setattr(c,'_language_token_distribution',old_attr)
    else:delattr(c,'_language_token_distribution')
   assert owner()==pin
   if label=='after_training'and case.split=='train':
    assert len(observed)==1;train_reads.extend(observed);emit({'stage':'train_free_read',**observed[0]})
   emit({'stage':'free','label':label,'case':case.key,'row':r,'mods':list(mods),'preps':list(preps)})
 assert owner()==pin;emit({'stage':'state_restore','label':label,'exact':True})
try:
 emit({'stage':'start','runtime':runtime_source_sha256(),'torch':torch.__version__,'seed':a.seed,'arm':a.arm,'cases':[dataclasses.asdict(z)|{'ids':c.encode_text(z.prompt)}for z in cases],'owner':owner(),'frames':frames,'negative_source_preflight':preflight})
 evaluate('initial');base=[z for z in cases if z.split=='train']
 for wave in range(1,4):
  schedule=[]
  for rep in range(3):
   for j in range(2):
    pair=base[2*j:2*j+2];reverse=((wave-1)*3+rep+j)%2==1;schedule.extend(pair[::-1]if reverse else pair)
  pairs=[TokenizedDialogPair('ask_to_test_relational_pointer',c.encode_text(z.prompt),[z.target],1.,split='train')for z in schedule]
  before=owner();mods.clear();preps.clear();credits=[];old=l.learn
  @functools.wraps(old)
  def learn(out,target,*args,**kw):
   res=old(out,target,*args,**kw);credits.append({'target':int(target),'updated':bool(res.get('updated')),'frames':[int(f.tick_id)for f in out.zone_event_frames]});return res
  l.learn=learn;c.life.cfg.language_full_window=True
  try:r=c.train_wave_with_neuromodulator_reward(pairs,wave_idx=wave,training_modules=('spiking','dendritic','hippocampus'),query_preparation_mode='consistent',mesh_recovery_extra_windows=0)
  finally:delattr(l,'learn');c.life.cfg.language_full_window=False
  after=owner();emit({'stage':'train','wave':wave,'schedule':[z.key for z in schedule],'ticks':after['clock']-before['clock'],'before':before,'after':after,'credits':credits,'updates':r.get('spiking_token_updates'),'mods':list(mods),'preps':list(preps)})
  check_vocab(c,ids)
 evaluate('after_training')
 import gzip
 tag=f'{a.seed}-{a.arm}';hist=list(map(json.loads,gzip.open(Path(__file__).parent.parent/'architecture-relational-source-pointer'/f'{tag}-results'/f'{tag}-main.jsonl.gz','rt')))
 gate={'W_exact':owner()['W']==hist[-1]['owner']['W'],'bank_exact':owner()['bank']==hist[-1]['owner']['bank'],'clock_exact':owner()['clock']==hist[-1]['owner']['clock']}
 assert all(gate.values());emit({'stage':'historical_gate',**gate})

 # Teacher continuation must first receive same allowed single recovery window as free native.
 # Actual route pulse only on genuine native position-1 eventless recovery.
 def teacher_stop_panel(case,mode):
  neural=[];actions=[];pos_state={'position':None};pending={'armed':False};observed=[];contents=[]
  original=c._language_token_distribution;had_dist='_language_token_distribution'in vars(c);old_dist=vars(c).get('_language_token_distribution')
  zones={id(col.pyr):i for i,col in enumerate(c.moe_cortex.columns)}
  original_present=c.life.present;had_present='present'in vars(c.life);old_present=vars(c.life).get('present')
  pool_type=type(c.moe_cortex.columns[0].pyr);original_pool=pool_type.step
  original_route=c.moe_cortex.route_top_k_columns;had_route='route_top_k_columns'in vars(c.moe_cortex);old_route=vars(c.moe_cortex).get('route_top_k_columns')
  @functools.wraps(original)
  def dist(q,prefix,pos,*args,**kw):
   pos_state['position']=int(pos)
   if int(pos)==1:
    assert list(prefix)==[case.target];kw['mesh_recovery_extra_windows']=0 if mode=='stock0'else 1
   try:
    out=original(q,prefix,pos,*args,**kw);tokens,score,f0,_=out;assert tokens==ids
    read=l.decoder_input(l.last_features).detach();W=l.w_projector;predscore=(read.to(W)@W).to(score);event=bool(l.last_spike_nonzero)
    receipt={'position':int(pos),'eventful':event,'feature_sha':sha(read),'score_sha':sha(score),'winner':int(tokens[int(score.argmax())])if event else None,'dot_error':float((predscore-score).abs().max()),'frame_ticks':[int(f.tick_id)for f in f0.zone_event_frames]}
    if int(pos)==1:observed.append(receipt)
    elif int(pos)==0:contents.append(receipt)
    return out
   finally:pos_state['position']=None
  @functools.wraps(original_pool)
  def pool(pool0,*args,**kw):
   z=zones.get(id(pool0));res=original_pool(pool0,*args,**kw)
   if z is not None and pos_state['position']==1:
    neural.append({'zone':z,'clock':int(c.chemistry.tick),'ado':float(c.chemistry.zone_ado[z]),'atp':float(c.chemistry.zone_atp[z]),'spikes':int(res.s.count_nonzero()),'margin':float((res.v_s_pre_reset-res.theta_eff).max())})
   return res
  @functools.wraps(original_present)
  def recovery_present(*args,**kw):
   if pos_state['position']==1 and kw.get('token_event_at_start')is False and not actions and not pending['armed'] and neural and c.chemistry.is_awake and kw.get('plastic_override')is False:
    best=min({t['zone']for t in neural},key=lambda k:(-max(t['margin']for t in neural if t['zone']==k),k))
    pending.update(armed=True,previous_best=best,previous_clock=int(c.chemistry.tick))
   return original_present(*args,**kw)
  @functools.wraps(original_route)
  def routed(*args,**kw):
   result=original_route(*args,**kw)
   if not pending['armed'] or pos_state['position']!=1:return result
   import sys
   frame=sys._getframe(1)
   while frame is not None and not (frame.f_code.co_name=='step'and frame.f_globals.get('__name__')=='ziwago.cortex.moe_cortex'and frame.f_locals.get('self')is c.moe_cortex):frame=frame.f_back
   assert frame is not None and frame.f_locals.get('organism_context') is not None
   context=frame.f_locals['organism_context'];assert context['zone_ado'] is c.chemistry.zone_ado and not context['learning_enabled'] and not context['is_sleep_tick']
   active,gates=result;assert isinstance(active,list)and active and len(gates)==len(c.moe_cortex.columns)
   best=pending['previous_best'];ado=c.chemistry.zone_ado.detach().clone();opp=(best+2)%len(c.moe_cortex.columns);drop=.25*min(float(ado[best]),float(ado[opp]));assert drop>=0 and float(ado.sum())>0
   route_best=min(active,key=lambda k:(-float(gates[k]),k));dose=torch.zeros_like(ado)
   if mode=='recovery_high':dose[route_best]=drop
   elif mode=='recovery_uniform':dose=ado*(drop/float(ado.sum()))
   elif mode in ('stock0','recovery_stock'):drop=0.
   else:raise ValueError(mode)
   assert bool((dose<=ado).all())
   if mode in ('recovery_high','recovery_uniform'):
    with torch.no_grad():
     c.chemistry.zone_ado.sub_(dose)
     for cid,col in enumerate(c.moe_cortex.columns):
      z=float(c.chemistry.zone_ado[cid]);col.pyr.ado_i.fill_(z);col._mod_ctx['a1_gain']=1./(1.+(z/.35)**2)
   after=c.chemistry.zone_ado.detach().clone();actual=float((ado-after).sum());assert abs(actual-drop)<1e-6 and bool((after>=0).all())
   actions.append({'clock':int(c.chemistry.tick),'mode':mode,'previous_best':best,'actual_active':active,'gate_weights':[float(g)for g in gates],'route_best':route_best,'drop':actual,'dose':dose.tolist(),'ado_before':ado.tolist(),'ado_after':after.tolist(),'previous_clock':pending['previous_clock'],'previous_best_active':best in active})
   pending['armed']=False;return result
  c._language_token_distribution=dist;pool_type.step=pool;c.life.present=recovery_present;c.moe_cortex.route_top_k_columns=routed
  try:ret=c.teacher_forced_likelihood(case.prompt,case.color,native_trace_diagnostics=True)
  finally:
   pool_type.step=original_pool
   if had_route:setattr(c.moe_cortex,'route_top_k_columns',old_route)
   else:delattr(c.moe_cortex,'route_top_k_columns')
   if had_present:setattr(c.life,'present',old_present)
   else:delattr(c.life,'present')
   if had_dist:setattr(c,'_language_token_distribution',old_dist)
   else:delattr(c,'_language_token_distribution')
  assert len(observed)==len(contents)==1
  return {'case':case.key,'mode':mode,'STOP':observed[0],'content':contents[0],'physical_ticks':ret.get('measured_physical_ticks',0),'neural':neural,'actions':actions}
 pin=owner()
 for mode in ('stock0','recovery_stock','recovery_high','recovery_uniform'):
  for case in base:
   rec=teacher_stop_panel(case,mode);assert owner()==pin;emit({'stage':'teacher_panel',**rec,'exact_owner':True})
  emit({'stage':'teacher_panel_restore','mode':mode,'exact':True})
 emit({'stage':'summary','status':'complete','owner':owner()})
finally:c.close()
