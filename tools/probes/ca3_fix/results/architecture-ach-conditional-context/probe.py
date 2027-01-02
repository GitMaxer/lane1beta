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
p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--seed',type=int,choices=(2191,2197),required=True);p.add_argument('--arm',choices=('stock','sham','color'),required=True);a=p.parse_args()
torch.set_num_threads(1);random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed)
def emit(x):print(json.dumps(x,allow_nan=False),flush=True)
c=Flat(root=a.assets,workers=1,cpu_threads=1,seed=a.seed,cortical_shape=(4,256),speech_representation='coincidence',collect_telemetry=False)
ids=list(range(50257));l=c.spiking_language_loop;l.ensure_tokens(ids);check_vocab(c,ids)
names,colors={2191:(('lamp','book'),('red','blue')),2197:(('clock','bowl'),('tan','pink'))}[a.seed]
templates=('The label reads {}. Report the code.','I see {}. What is its code?','The card shows {}. Say its code.','The object is {}. Give its code.')
levels=(.15,1.25)
cases=[]
for i,t in enumerate(templates):
 for j,name in enumerate(names):
  for ctx in (0,1):
   answer=colors[j^ctx];target=c.encode_text(answer);assert len(target)==1
   prompt=t.format(name);split='train'if i<2 else 'heldout';key=f'{split}-{i}-{j}-{ctx}'
   cases.append(Case(key,'A',split,'low'if ctx==0 else 'high',prompt,target[0],answer,f'{split}-{i}-{j}',j,ctx))
assert len(cases)==16 and len({tuple(c.encode_text(z.prompt))for z in cases})==8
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
 # Fixed coordinate transform of full prompt residual, not an output or word-ID map.
 shift=normalize(raw.roll(13,dims=0),dim=0);new=normalize(raw+beta*shift,dim=0)if beta!=0 else raw
 r['ordered_input']=new.detach().cpu().numpy().copy()
 mods.append({'ach':ach,'beta':beta,'raw_sha':sha(raw),'new_sha':sha(new),'input_ids':r['prompt_ids']})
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
     r=free(c,case,ids,cache,recovery=1,release=True,max_tokens=3)
     assert owner()==installed
     emit({'stage':'free','label':label,'ctx':ctx,'case':case.key,'row':r,'mods':list(mods),'preps':list(preps)})
  finally:
   c.load_runtime_state(snapshot,remove_missing_attributes=True);l=c.spiking_language_loop
   random.setstate(rng[0]);np.random.set_state(rng[1]);torch.set_rng_state(rng[2]);active_level=None
  assert owner()==pin;emit({'stage':'state_restore','label':label,'ctx':ctx,'exact':True,'owner':pin})
 assert owner()==panel_owner
try:
 emit({'stage':'start','runtime':runtime_source_sha256(),'torch':torch.__version__,'seed':a.seed,'arm':a.arm,'cases':[dataclasses.asdict(z)|{'ids':c.encode_text(z.prompt)}for z in cases],'owner':owner(),'levels':levels})
 evaluate('initial')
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
  after=owner();emit({'stage':'train','wave':wave,'ctx':ctx,'schedule':[z.key for z in schedule],'ticks':after['clock']-before['clock'],'before':before,'after':after,'credits':credit,'updates':r.get('spiking_token_updates'),'mods':list(mods),'preps':list(preps)})
  check_vocab(c,ids);active_level=None
 evaluate('after_training')
 emit({'stage':'summary','status':'complete','owner':owner()})
finally:c.close()
