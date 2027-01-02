"""Actual native conditional-context learning, same BPE prompt different ACh context."""
import argparse,dataclasses,functools,json,random,gzip
import scope_policy as policy
from pathlib import Path
import numpy as np
import torch
from torch.nn.functional import normalize
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat,ExternalEvaluationBackupCache
from ziwago.organism.trainer_handoff import data_sha256 as sha,runtime_source_sha256
from ziwago.cognition.language import query_preparation as qp
from ziwago.app.data import TokenizedDialogPair
from tools.probes.native_full_vocab_retention import Case,free,check_vocab,digest
p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--seed',type=int,choices=(2237,2239),required=True);p.add_argument('--arm',choices=('neutral','color'),required=True);a=p.parse_args()
torch.set_num_threads(1);random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed)
def emit(x):print(json.dumps(x,allow_nan=False),flush=True)
c=Flat(root=a.assets,workers=1,cpu_threads=1,seed=a.seed,cortical_shape=(4,256),speech_representation='coincidence',collect_telemetry=False)
ids=list(range(50257));l=c.spiking_language_loop;l.ensure_tokens(ids);check_vocab(c,ids)
import os,re
families,colors={
 2237:((('work','working','worked','worker'),('search','searching','searched','searcher')),('red','blue')),
 2239:((('clean','cleaning','cleaned','cleaner'),('train','training','trained','trainer')),('tan','pink'))}[a.seed]
levels=(.15,1.25)
templates=('The label reads {}. Report the code.','I see {}. What is its code?')
cases=[]
for condition,forms,view in [('train',(0,1),0),('heldout-wording',(0,1),1),('heldout-form',(2,3),0),('heldout-both',(2,3),1)]:
 split='train'if condition=='train'else 'heldout'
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
near={2237:('workshop','workforce','searchlight','searchable'),2239:('cleanse','cleanroom','trainstation','trainload')}[a.seed]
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
 q=max(-1.,min(1.,(ach-.7)/.55))
 beta=.4*q if a.arm=='color'else .4 if a.arm=='sham'else 0.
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
observed={}
def durable():
 return {'W':sha(l.w_projector),'bank':owner()['bank'],**policy.rep(c),**policy.column_weights(c)}
def read_with_pyr(case,cache):
 neural=[];phase={'position':None}
 original=c._language_token_distribution;had='_language_token_distribution'in vars(c)
 prior=vars(c).get('_language_token_distribution')
 zones={id(col.pyr):i for i,col in enumerate(c.moe_cortex.columns)}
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
 c._language_token_distribution=dist;pool_type.step=pool
 try:r0=free(c,case,ids,cache,recovery=1,release=True,max_tokens=3)
 finally:
  pool_type.step=original_pool
  if had:setattr(c,'_language_token_distribution',prior)
  else:delattr(c,'_language_token_distribution')
 return r0,neural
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
     r,neural=read_with_pyr(case,cache)
     assert owner()==installed
     rec={'stage':'free','label':label,'ctx':ctx,'case':case.key,'row':r,'mods':list(mods),'preps':list(preps),'neural':neural};observed.setdefault(label,[]).append(rec);emit(rec)
  finally:
   c.load_runtime_state(snapshot,remove_missing_attributes=True);l=c.spiking_language_loop
   random.setstate(rng[0]);np.random.set_state(rng[1]);torch.set_rng_state(rng[2]);active_level=None
  assert owner()==pin;emit({'stage':'state_restore','label':label,'ctx':ctx,'exact':True,'owner':pin})
 assert owner()==panel_owner
def retry():
 global active_level,l
 tag=f'{a.seed}-{a.arm}';root=Path(__file__).parent.parent/'architecture-ach-type-physiology'
 hist=list(map(json.loads,gzip.open(root/f'{tag}-results'/f'{tag}-main.jsonl.gz','rt')))
 historical_owner_exact=owner()==hist[-1]['owner']
 allrows=observed['after_training'];prior=[z for z in hist if z['stage']=='free'and z['label']=='after_training'];assert len(allrows)==len(prior)==32
 fields=('decision_ids','full_rank','physical_ticks','exact_eos','finish_reason')
 count=sum(x['case']==y['case']and x['ctx']==y['ctx']and x['neural']==y['neural']and x['preps']==y['preps']and all(x['row'][k]==y['row'][k]for k in fields)for x,y in zip(allrows,prior))
 emit({'stage':'historical_comparison','exact':count,'n':32,'owner_exact':historical_owner_exact,'independent_reacquisition':True});assert count==32
 for ctx in (0,1):
  failed=[z for z in allrows if z['ctx']==ctx and not z['row']['full_rank'][0]['eventful']and not z['row']['decision_ids']and z['row']['finish_reason']=='no_mesh_event']
  assert all(z['neural'] and not any(t['spikes']for t in z['neural'])for z in failed)
  # Selection uses direct actual stock physical margin only; no target or intended output.
  groups={}
  for z in failed:
   best=min({t['zone']for t in z['neural']},key=lambda k:(-max(t['margin']for t in z['neural']if t['zone']==k),k))
   groups.setdefault(best,[]).append(z)
  emit({'stage':'retry_scope','ctx':ctx,'groups':{str(k):[z['case']for z in v]for k,v in groups.items()}})
  for best,rr in sorted(groups.items()):
   if ctx!=1 or best!=3:continue
   assert a.seed==2237 and len(rr)==6
   selected=[case for case in cases if case.key in {z['case']for z in rr}];stock={z['case']:z for z in rr};sham=(best+2)%4
   for mode in ('local_best','local_opposite','uniform_budget','global25'):
    pin=owner();snap=c.export_runtime_state();rng=(random.getstate(),np.random.get_state(),torch.get_rng_state())
    active_level=levels[ctx];c.chemistry.s.ach=active_level;ctxpin=owner();ds=durable()
    try:
     ado=c.chemistry.zone_ado.detach().clone();drop=.25*min(float(ado[best]),float(ado[sham]));assert drop>0 and float(ado.sum())>0
     with torch.no_grad():
      if mode=='local_best':c.chemistry.zone_ado[best]-=drop
      elif mode=='local_opposite':c.chemistry.zone_ado[sham]-=drop
      elif mode=='uniform_budget':c.chemistry.zone_ado.mul_(1.-drop/float(ado.sum()))
      else:c.chemistry.zone_ado.mul_(.75);drop=.25*float(ado.sum())
     after=c.chemistry.zone_ado.detach().clone();real=float((ado-after).sum());assert abs(real-drop)<1e-6 and bool((after>=0).all())
     installed=owner();assert durable()==ds and c.chemistry.is_awake and installed['clock']==ctxpin['clock']
     emit({'stage':'retry_intervention','ctx':ctx,'best':best,'sham':sham,'mode':mode,'target_drop':drop,'actual_drop':real,'ado_before':ado.tolist(),'ado_after':after.tolist(),'before':ctxpin,'after':installed})
     with ExternalEvaluationBackupCache() as cache:
      for case in selected:
       assert owner()==installed;preps.clear();mods.clear();r0,neural=read_with_pyr(case,cache);assert owner()==installed and durable()==ds
       z=stock[case.key];same=preps[0]['chosen_sha']==z['preps'][0]['chosen_sha']and preps[0]['actual_ach_at_prep']==z['preps'][0]['actual_ach_at_prep']
       emit({'stage':'retry','ctx':ctx,'mode':mode,'best':best,'sham':sham,'case':case.key,'same_context_cue':same,'row':r0,'mods':list(mods),'preps':list(preps),'neural':neural})
    finally:
     c.load_runtime_state(snap,remove_missing_attributes=True);l=c.spiking_language_loop
     random.setstate(rng[0]);np.random.set_state(rng[1]);torch.set_rng_state(rng[2]);active_level=None
    assert owner()==pin;emit({'stage':'retry_restore','ctx':ctx,'mode':mode,'best':best,'exact':True,'owner':pin})

try:
 emit({'stage':'start','runtime':runtime_source_sha256(),'torch':torch.__version__,'seed':a.seed,'arm':a.arm,'cases':[dataclasses.asdict(z)|{'ids':c.encode_text(z.prompt)}for z in cases],'owner':owner(),'levels':levels,'source_fit':source_fit})
 # Historical initial and per-wave state exact; initial free panel previously restored RNG and owner.
 tag=f'{a.seed}-{a.arm}';root=Path(__file__).parent.parent/'architecture-ach-type-physiology'
 hist=list(map(json.loads,gzip.open(root/f'{tag}-results'/f'{tag}-main.jsonl.gz','rt')))
 assert owner()==hist[0]['owner'] and a.arm=='color';ht=[z for z in hist if z['stage']=='train']
 emit({'stage':'initial_gate','owner_exact':True,'source':'Stage56','independent_reacquisition':True,'initial_free_omitted':True})
 # Counterbalanced fixed order, equal native exposure, mirrored within each wave.
 for wave,ctx in enumerate((0,1,1,0,1,0,0,1),start=1):
  active_level=levels[ctx];c.chemistry.s.ach=active_level
  base=[z for z in cases if z.split=='train'and z.role==ctx];assert len(base)==4
  schedule=[]
  for j in range(3):
   seq=base if (j+wave)%2==0 else base[::-1]
   schedule.extend(seq)
  pairs=[TokenizedDialogPair('ask_to_test_ach_context',c.encode_text(z.prompt),[z.target],1.,split='train')for z in schedule]
  before=owner();preps.clear();mods.clear();credit=[]
  original_learn=l.learn
  @functools.wraps(original_learn)
  def learn(out,target,*args,**kw):
   res=original_learn(out,target,*args,**kw);credit.append({'target':int(target),'updated':bool(res.get('updated')),'frames':[int(f.tick_id)for f in out.zone_event_frames]});return res
  l.learn=learn;c.life.cfg.language_full_window=True
  try:r=c.train_wave_with_neuromodulator_reward(pairs,wave_idx=wave,training_modules=('spiking','dendritic','hippocampus'),query_preparation_mode='consistent',mesh_recovery_extra_windows=0)
  finally:delattr(l,'learn');c.life.cfg.language_full_window=False
  after=owner();gate={'before':before==ht[wave-1]['before'],'after':after==ht[wave-1]['after'],'credit':credit==ht[wave-1]['credits'],'after_fields':{k:after[k]==ht[wave-1]['after'][k] for k in after}};emit({'stage':'train_gate','wave':wave,'exact':gate});assert gate['credit'] and all(gate['after_fields'][k] for k in ('clock','W','bank','ach'));emit({'stage':'train','wave':wave,'ctx':ctx,'schedule':[z.key for z in schedule],'ticks':after['clock']-before['clock'],'before':before,'after':after,'credits':credit,'updates':r.get('spiking_token_updates'),'mods':list(mods),'preps':list(preps)})
  check_vocab(c,ids);active_level=None
 evaluate('after_training')
 retry()
 emit({'stage':'summary','status':'complete','owner':owner()})
finally:c.close()
