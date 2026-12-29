"""Actual native conditional-context learning, same BPE prompt different ACh context."""
import argparse,dataclasses,functools,json,random
from pathlib import Path
import numpy as np
import torch
from torch.nn.functional import normalize
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat,ExternalEvaluationBackupCache
from ziwago.organism.trainer_handoff import data_sha256 as sha,runtime_source_sha256
from ziwago.cognition.language import query_preparation as qp
from ziwago.app.data import TokenizedDialogPair
from tools.probes.native_full_vocab_retention import Case,free,check_vocab,digest
p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--seed',type=int,choices=(2381,2383),required=True);p.add_argument('--arm',choices=('single','dual'),required=True);a=p.parse_args()
torch.set_num_threads(1);random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed)
def emit(x):print(json.dumps(x,allow_nan=False),flush=True)
c=Flat(root=a.assets,workers=1,cpu_threads=1,seed=a.seed,cortical_shape=(4,256),speech_representation='coincidence',collect_telemetry=False)
ids=list(range(50257));l=c.spiking_language_loop;l.ensure_tokens(ids);check_vocab(c,ids)
import os,re
families,colors={
 2381:((('paint','painting','painted','painter'),('farm','farming','farmed','farmer')),('black','white')),
 2383:((('jump','jumping','jumped','jumper'),('mark','marking','marked','marker')),('gray','brown'))}[a.seed]
levels=(.4,.6)
templates=('The label reads {}. Report the code.','I see {}. What is its code?','I notice {}. Name the value.')
cases=[]
for condition,forms,view in [('train',(0,1),0),('alt-train-view',(0,1),1),('heldout-wording',(0,1),2),('heldout-both',(2,3),2)]:
 split='train'if condition in ('train','alt-train-view')else 'heldout'
 for i in forms:
  for j,family in enumerate(families):
   for ctx in (0,1):
    w=family[i];answer=colors[j^ctx];target=c.encode_text(answer);assert len(target)==1
    prompt=templates[view].format(w);pair=f'{condition}-{i}-{j}';key=f'{pair}-{ctx}'
    cases.append(Case(key,'A',split,'low'if ctx==0 else 'high',prompt,target[0],answer,pair,j,ctx))
assert len(cases)==32 and len({tuple(c.encode_text(z.prompt))for z in cases})==16
# Source-only paired lexical lessons, no target IDs or heldout words.
calibration=(('pack','packing','packed','packer'),('like','liking','liked','liker'))
suffixes=sorted({w[len(os.path.commonprefix(group)):]for group in calibration for w in group})
training_sources=[tuple(g[:2])for g in families];stems=[os.path.commonprefix(g)for g in training_sources]
assert len(stems)==len(set(stems))==2 and all(len(s)>=3 for s in stems)
def word_vec(w):return normalize(torch.stack([normalize(c.get_vec64(t),dim=0)for t in c.encode_text(w)]).mean(0),dim=0)
prototypes=[normalize(torch.stack([word_vec(w)for w in group]).mean(0),dim=0)for group in training_sources]
center=torch.stack(prototypes).mean(0);identity_axis={i:normalize(v-center,dim=0)for i,v in enumerate(prototypes)}
def qualified(w):
 matches=[i for i,s in enumerate(stems)if w.startswith(s)and w[len(s):]in suffixes]
 return matches[0]if len(matches)==1 else None
assert all(qualified(w)==i for i,g in enumerate(training_sources)for w in g)
source_fit={'stems':stems,'suffixes':suffixes,'calibration':calibration,'source_train':training_sources,'prototype_sha':[sha(p)for p in prototypes],'center_sha':sha(center),'axis_sha':{k:sha(v)for k,v in identity_axis.items()}}
near={2381:('paintbox','paintbrush','farmhouse','farmyard'),2383:('jumpstart','jumpseat','market','marksmanship')}[a.seed]
source_fit['negative_source_preflight']=[{'word':w,'bpe':c.encode_text(w),'qualified':qualified(w)}for w in near]
assert all(z['qualified']is None for z in source_fit['negative_source_preflight'])

# Only actual chemistry value drives modulation; intervention schedule does not
# enter the cue except by setting the actual state before each query prep.
active_level=None;mods=[];preps=[]
native_prepare=c._prepare_language_query
@functools.wraps(native_prepare)
def prepare(prompt,q,*args,**kw):
 assert active_level is not None
 c.chemistry.s.ach=float(active_level)
 before=int(c.chemistry.tick)
 kw['query_preparation_mode']='consistent'
 out=native_prepare(prompt,q,*args,**kw)
 preps.append({'actual_ach_at_prep':active_level,'after_ach':float(c.chemistry.s.ach),'raw_sha':sha(q),'chosen_sha':sha(out[0]),'poles':[sha(v)for v in out[1]],'clock_before':before,'clock_after':int(c.chemistry.tick)})
 return out
c._prepare_language_query=prepare
original_residual=qp.prepare_ordered_residual_input
@functools.wraps(original_residual)
def colored(core,prompt,native,**kw):
 raw,r=original_residual(core,prompt,native,**kw)
 ach=float(core.chemistry.s.ach)
 q=max(-1.,min(1.,(ach-.5)/.1))
 beta=.4*q
 # Preserve full original prompt residual; bind actual context to an
 # independently source-calibrated changing identity axis, not target ID.
 words=re.findall(r'[A-Za-z]+',core.decode_tokens(r['sensory_ids']).lower())
 seen=[i for w in words if (i:=qualified(w))is not None]
 supported=len(seen)==1
 # Sham fixed sign: still the same identity channel, no context distinction.
 if not supported:beta=0.
 shift=identity_axis[seen[0]].to(raw)if supported else raw
 new=normalize(raw+beta*shift,dim=0)if beta!=0 else raw
 r['ordered_input']=new.detach().cpu().numpy().copy()
 mods.append({'ach':ach,'beta':beta,'raw_sha':sha(raw),'new_sha':sha(new),'input_ids':r['prompt_ids'],'identity_supported':supported,'source_identity':seen[0]if supported else None})
 return new,r
qp.prepare_ordered_residual_input=colored
original_generate=c.pure_neural_generate_response
@functools.wraps(original_generate)
def generate(*args,**kw):
 kw['query_preparation_mode']='consistent';return original_generate(*args,**kw)
c.pure_neural_generate_response=generate
def owner():
 r=c.dendritic_plateau_readout
 return {'digest':digest(c),'clock':int(c.chemistry.tick),'W':sha(l.w_projector),'bank':sha((r.w_ca3_attractors,r.w_ca3_sdr,r.w_ca3_salience,r.sdr_column_usage)),'ach':float(c.chemistry.s.ach)}
window_mode='stock';observed={};actual_train=[]
def read_with_pyr(case,cache):
 neural=[];actions=[];phase={'position':None}
 original=c._language_token_distribution;had='_language_token_distribution'in vars(c)
 prior=vars(c).get('_language_token_distribution')
 zones={id(col.pyr):i for i,col in enumerate(c.moe_cortex.columns)}
 original_present=c.life.present;had_present='present'in vars(c.life);old_present=vars(c.life).get('present')
 pool_type=type(c.moe_cortex.columns[0].pyr);original_pool=pool_type.step
 @functools.wraps(original)
 def dist(*args,**kw):
  phase['position']=int(args[2]if len(args)>2 else kw['pos'])
  try:return original(*args,**kw)
  finally:phase['position']=None
 @functools.wraps(original_pool)
 def pool(pool0,*args,**kw):
  z=zones.get(id(pool0));res=original_pool(pool0,*args,**kw)
  if z is not None and phase['position']==0:
   neural.append({'zone':z,'clock':int(c.chemistry.tick),'ado':float(c.chemistry.zone_ado[z]),'atp':float(c.chemistry.zone_atp[z]),'spikes':int(res.s.count_nonzero()),'margin':float((res.v_s_pre_reset-res.theta_eff).max())})
  return res
 original_route=c.moe_cortex.route_top_k_columns;had_route='route_top_k_columns'in vars(c.moe_cortex);old_route=vars(c.moe_cortex).get('route_top_k_columns')
 pending={'armed':False}
 @functools.wraps(original_present)
 def recovery_present(*args,**kw):
  if phase['position']==0 and kw.get('token_event_at_start')is False and not actions and not pending['armed'] and neural and c.chemistry.is_awake and kw.get('plastic_override')is False:
   best=min({t['zone']for t in neural},key=lambda k:(-max(t['margin']for t in neural if t['zone']==k),k))
   pending.update(armed=True,previous_best=best,previous_clock=int(c.chemistry.tick),previous_pyr_count=sum(t['spikes']for t in neural))
  return original_present(*args,**kw)
 @functools.wraps(original_route)
 def routed(*args,**kw):
  # Exact actual router result delivered unchanged to caller. Actuate only after
  # its choice, before any actual cortical cell step in this continuation.
  result=original_route(*args,**kw)
  if not pending['armed'] or phase['position']!=0:return result
  import sys
  frame=sys._getframe(1)
  # Native read_only_step/no_learning wrappers sit between actual route
  # and owning cortical step; require the exact module and self, not a
  # guessed immediate stack frame.
  while frame is not None and not (frame.f_code.co_name=='step' and frame.f_globals.get('__name__')=='ziwago.cortex.moe_cortex'and frame.f_locals.get('self')is c.moe_cortex):frame=frame.f_back
  assert frame is not None and frame.f_locals.get('organism_context') is not None
  context=frame.f_locals['organism_context'];assert context['zone_ado'] is c.chemistry.zone_ado and not context['learning_enabled'] and not context['is_sleep_tick']
  active,gates=result;assert isinstance(active,list) and active and len(gates)==len(c.moe_cortex.columns)
  best=pending['previous_best'];ado=c.chemistry.zone_ado.detach().clone();opp=(best+2)%len(c.moe_cortex.columns);drop=.25*min(float(ado[best]),float(ado[opp]));assert drop>=0 and float(ado.sum())>0
  route_best=min(active,key=lambda k:(-float(gates[k]),k))
  dose=torch.zeros_like(ado)
  if window_mode=='previous':dose[best]=drop
  elif window_mode=='routed_single':dose[route_best]=drop
  elif window_mode=='routed_share':dose[active]=drop/len(active)
  elif window_mode=='uniform':dose=ado*(drop/float(ado.sum()))
  elif window_mode=='stock':drop=0.
  else:raise ValueError(window_mode)
  assert bool((dose<=ado).all())
  if window_mode!='stock':
   with torch.no_grad():
    c.chemistry.zone_ado.sub_(dose)
    # Native step has already copied actual per-zone A1 receptor/ADO inputs
    # upstream of route selection; synchronize exactly those actuators to
    # the same modified current owner chemistry, keep routing/gates unchanged.
    for cid,col in enumerate(c.moe_cortex.columns):
     z=float(c.chemistry.zone_ado[cid]);col.pyr.ado_i.fill_(z);col._mod_ctx['a1_gain']=1./(1.+(z/.35)**2)
  after=c.chemistry.zone_ado.detach().clone();actual=float((ado-after).sum());assert abs(actual-drop)<1e-6 and bool((after>=0).all())
  actions.append({'clock':int(c.chemistry.tick),'mode':window_mode,'previous_best':best,'matched_opposite':opp,'actual_active':active,'gate_weights':[float(g) for g in gates],'route_best':route_best,'drop':actual,'dose':dose.tolist(),'ado_before':ado.tolist(),'ado_after':after.tolist(),'previous_pyr_count':pending['previous_pyr_count'],'previous_clock':pending['previous_clock'],'actual_ach':float(c.chemistry.s.ach),'previous_best_active':best in active})
  pending['armed']=False;return result
 c._language_token_distribution=dist;pool_type.step=pool;c.life.present=recovery_present;c.moe_cortex.route_top_k_columns=routed
 try:r0=free(c,case,ids,cache,recovery=1,release=True,max_tokens=3)
 finally:
  pool_type.step=original_pool
  if had_route:setattr(c.moe_cortex,'route_top_k_columns',old_route)
  else:delattr(c.moe_cortex,'route_top_k_columns')
  if had_present:setattr(c.life,'present',old_present)
  else:delattr(c.life,'present')
  if had:setattr(c,'_language_token_distribution',prior)
  else:delattr(c,'_language_token_distribution')
 return r0,neural,actions
def evaluate(label):
 global active_level,l
 panel_owner=owner()
 for ctx in (0,1):
  pin=owner();snapshot=c.export_runtime_state();rng=(random.getstate(),np.random.get_state(),torch.get_rng_state())
  active_level=levels[ctx];c.chemistry.s.ach=active_level;installed=owner()
  try:
   with ExternalEvaluationBackupCache() as cache:
    for case in [z for z in cases if z.role==ctx]:
     assert owner()==installed
     preps.clear();mods.clear()
     r,neural,actions=read_with_pyr(case,cache)
     assert owner()==installed
     observed.setdefault(label,[]).append({'case':case.key,'row':r});emit({'stage':'free','label':label,'ctx':ctx,'case':case.key,'row':r,'mods':list(mods),'preps':list(preps),'neural':neural,'actions':actions,'window_mode':window_mode})
  finally:
   c.load_runtime_state(snapshot,remove_missing_attributes=True);l=c.spiking_language_loop
   random.setstate(rng[0]);np.random.set_state(rng[1]);torch.set_rng_state(rng[2]);active_level=None
  assert owner()==pin;emit({'stage':'state_restore','label':label,'ctx':ctx,'exact':True,'owner':pin})
 assert owner()==panel_owner
try:
 emit({'stage':'start','runtime':runtime_source_sha256(),'torch':torch.__version__,'seed':a.seed,'arm':a.arm,'cases':[dataclasses.asdict(z)|{'ids':c.encode_text(z.prompt)}for z in cases],'owner':owner(),'levels':levels,'source_fit':source_fit})
 assert a.arm=='dual' # same independently reacquired source-view owner; historical initial eval is state-restored
 # Counterbalanced fixed order, equal native exposure, mirrored within each wave.
 for wave,ctx in enumerate((0,1,1,0,1,0,0,1),start=1):
  active_level=levels[ctx];c.chemistry.s.ach=active_level
  base=[z for z in cases if z.key.startswith('train-') and z.role==ctx];assert len(base)==4
  alt={z.key.replace('alt-train-view-','train-'):z for z in cases if z.key.startswith('alt-train-view-') and z.role==ctx};assert len(alt)==4
  schedule=[]
  for j in range(3):
   seq=base if (j+wave)%2==0 else base[::-1]
   schedule.extend([alt[z.key] if a.arm=='dual' and (j+wave)%2==0 else z for z in seq])
  pairs=[TokenizedDialogPair('ask_to_test_ach_context',c.encode_text(z.prompt),[z.target],1.,split='train')for z in schedule]
  before=owner();preps.clear();mods.clear();credit=[]
  original_learn=l.learn
  @functools.wraps(original_learn)
  def learn(out,target,*args,**kw):
   res=original_learn(out,target,*args,**kw);credit.append({'target':int(target),'updated':bool(res.get('updated')),'frames':[int(f.tick_id)for f in out.zone_event_frames]});return res
  l.learn=learn;c.life.cfg.language_full_window=True
  try:r=c.train_wave_with_neuromodulator_reward(pairs,wave_idx=wave,training_modules=('spiking','dendritic','hippocampus'),query_preparation_mode='consistent',mesh_recovery_extra_windows=0)
  finally:delattr(l,'learn');c.life.cfg.language_full_window=False
  after=owner();emit({'stage':'train','wave':wave,'ctx':ctx,'schedule':[z.key for z in schedule],'ticks':after['clock']-before['clock'],'before':before,'after':after,'credits':credit,'updates':r.get('spiking_token_updates'),'mods':list(mods),'preps':list(preps)})
  actual_train.append({'wave':wave,'W':after['W'],'bank':after['bank'],'credits':credit});check_vocab(c,ids);active_level=None
 import gzip
 hist=list(map(json.loads,gzip.open(Path(__file__).parent.parent/'architecture-ach-type-multiview-fresh'/f'{a.seed}-dual-results'/f'{a.seed}-dual-main.jsonl.gz','rt')))
 ht=[z for z in hist if z['stage']=='train'];assert len(actual_train)==len(ht)==8
 assert all(x['W']==y['after']['W']and x['bank']==y['after']['bank']and x['credits']==y['credits']for x,y in zip(actual_train,ht))
 assert owner()['W']==hist[-1]['owner']['W']and owner()['bank']==hist[-1]['owner']['bank']
 for window_mode in ('stock','routed_single','uniform'):
  evaluate('window_'+window_mode)
  if window_mode=='stock':
   prior={z['case']:z['row']for z in hist if z['stage']=='free'and z['label']=='after_training'};actual={z['case']:z['row']for z in observed['window_stock']};assert len(prior)==len(actual)==32 and all(actual[k]==prior[k]for k in prior)
   emit({'stage':'historical_gate','raw_exact':32,'train_W_bank_credit':8,'W_bank_exact':True})

 window_mode='stock';emit({'stage':'summary','status':'complete','owner':owner()})
finally:c.close()
