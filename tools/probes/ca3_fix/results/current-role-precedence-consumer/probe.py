"""Stage123: independent actual native consumer of explicit observed source precedence."""
import argparse,dataclasses,functools,json,random,subprocess
from pathlib import Path
import numpy as np,torch
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat,ExternalEvaluationBackupCache
from ziwago.organism.trainer_handoff import data_sha256 as sha,runtime_source_sha256
from ziwago.app.data import TokenizedDialogPair
from tools.probes.native_full_vocab_retention import Case,free,check_vocab,digest
p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--arm',choices=('stock','candidate'),required=True);p.add_argument('--seed',type=int,default=2441);a=p.parse_args()
torch.set_num_threads(1);random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed)
def emit(x):print(json.dumps(x,allow_nan=False),flush=True)
c=Flat(root=a.assets,workers=1,cpu_threads=1,seed=a.seed,cortical_shape=(4,256),speech_representation='coincidence',collect_telemetry=False)
ids=list(range(50257));l=c.spiking_language_loop;l.ensure_tokens(ids);check_vocab(c,ids)
# Explicitly installed synthetic prior via the public registration interface (not learned).
b=c.role_filler_binder;assert b.register_emergent_stdp_bindings({'directory':('folder',.9)})==1
assert b.extract_slot_bindings('store sealed folder inside cabinet')=={'directory':'folder'}
spec=[]
def add(key,prompt,role,split='heldout',explicit=None):
 answer={'directory':'red','archive':'blue'}[role];tid=c.encode_text(answer);assert len(tid)==1
 spec.append((Case(key,'A',split,'canonical' if split=='train' else 'source_alias',prompt,tid[0],answer,key,0,0),explicit))
for n,fmt in enumerate(('store sealed {} inside cabinet','keep clean {} inside locker')):
 for role in ('directory','archive'):add(f'train-{n}-{role}',fmt.format(role),role,'train')
add('implicit','store sealed folder inside cabinet','directory')
add('explicit-directory','store sealed folder inside cabinet','directory',explicit={'directory':'folder'})
add('explicit-archive','store sealed folder inside cabinet','archive',explicit={'archive':'folder'})
add('explicit-absent','store sealed folder inside cabinet','directory',explicit={'archive':'absent'})
add('multi-implicit','store sealed folder inside cabinet and keep it dry','directory')
add('multi-explicit','store sealed folder inside cabinet and keep it dry','archive',explicit={'archive':'folder'})
ep=0;curr_explicit=None;events=[];active=False
def measure(t):return {'sha':sha(t.detach()),'norm':float(t.norm())}
orig_rewrite=b.rewrite_utterance_to_canonical_for_ca3
@functools.wraps(orig_rewrite)
def rewrite(utt,bindings):
 out=orig_rewrite(utt,bindings)
 if active:events.append({'kind':'rewrite','utterance':utt,'bindings':dict(bindings),'canonical':out})
 return out
b.rewrite_utterance_to_canonical_for_ca3=rewrite
orig_p=c._prepare_language_query
@functools.wraps(orig_p)
def prepare(prompt,q,*args,**kw):
 kw['query_preparation_mode']='consistent'
 out=orig_p(prompt,q,*args,**kw)
 if active:events.append({'kind':'prepare','prompt':prompt,'bindings':kw.get('role_filler_bindings'),'raw':measure(q),'chosen':measure(out[0]),'poles':[measure(x) for x in out[1]],'indices':list(c.last_selected_ca3_pole_indices)})
 return out
c._prepare_language_query=prepare
orig_components=c._language_token_components
@functools.wraps(orig_components)
def components(q,prefix,pos,*args,**kw):
 out=orig_components(q,prefix,pos,*args,**kw)
 if active and int(pos)==0:
  events.append({'kind':'first_component','query':measure(q),'presented':measure(out[1].presented_input),'feature':measure(l.decoder_input(l.last_features)),'eventful':bool(l.last_spike_nonzero)})
 return out
c._language_token_components=components
orig_imprint=c._online_dopamine_imprint_from_user
@functools.wraps(orig_imprint)
def imprint(*args,**kw):
 if active:events.append({'kind':'imprint_entered','clock':int(c.chemistry.tick)})
 return orig_imprint(*args,**kw)
c._online_dopamine_imprint_from_user=imprint
og=c.pure_neural_generate_response
@functools.wraps(og)
def generate(*args,**kw):
 kw['query_preparation_mode']='consistent'
 if curr_explicit is not None:kw['role_filler_bindings']=curr_explicit
 return og(*args,**kw)
c.pure_neural_generate_response=generate
def owner():
 r=c.dendritic_plateau_readout
 return {'digest':digest(c),'clock':int(c.chemistry.tick),'W':sha(l.w_projector),'bank':sha((r.w_ca3_attractors,r.w_ca3_sdr,r.w_ca3_salience,r.sdr_column_usage)),'binder':dict(b.dynamic_stdp_role_map)}
def panel(phase):
 global curr_explicit,active
 pin=owner()
 with ExternalEvaluationBackupCache() as cache:
  for case,explicit in spec:
   assert owner()==pin;curr_explicit=explicit;events.clear();active=True
   try:r=free(c,case,ids,cache,recovery=1,release=True,max_tokens=3)
   finally:active=False;curr_explicit=None
   assert owner()==pin
   assert len([x for x in events if x['kind']=='prepare'])==1 and len([x for x in events if x['kind']=='first_component'])==1
   emit({'stage':'free','phase':phase,'case':case.key,'row':r,'events':list(events)})
 assert owner()==pin;emit({'stage':'state_restore','phase':phase,'exact':True})
def conflict():
 global curr_explicit,active
 pin=owner();events.clear();curr_explicit={'directory':'folder','archive':'Folder'};active=True
 ret=None;error=None
 try:
  with c.evaluation_context():
   try:ret=generate('store sealed folder inside cabinet',max_tokens=1,use_ngrams=False,beam_width=1,branch_factor=1,mesh_recovery_extra_windows=1)
   except ValueError as e:error=str(e)
 finally:active=False;curr_explicit=None
 assert owner()==pin
 emit({'stage':'explicit_conflict','error':error,'entered_imprint':any(x['kind']=='imprint_entered' for x in events),'events':list(events),'returned':ret is not None,'exact_owner':True})
try:
 emit({'stage':'start','runtime':runtime_source_sha256(),'checkout':subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),'torch':torch.__version__,'arm':a.arm,'seed':a.seed,'cases':[dataclasses.asdict(z)|{'explicit':e,'ids':c.encode_text(z.prompt)} for z,e in spec],'owner':owner(),'synthetic_prior':dict(b.dynamic_stdp_role_map)})
 conflict();panel('initial')
 train=[z for z,e in spec if z.split=='train']
 for wave in range(1,4):
  schedule=[]
  for rep in range(3):
   for j in range(2):
    pair=train[2*j:2*j+2];schedule.extend(pair[::-1] if ((wave-1)*3+rep+j)%2 else pair)
  pairs=[TokenizedDialogPair('ask_to_test_role_precedence',c.encode_text(z.prompt),[z.target],1.,split='train')for z in schedule]
  before=owner();c.life.cfg.language_full_window=True;credits=[];old=l.learn
  @functools.wraps(old)
  def learn(out,target,*args,**kw):
   res=old(out,target,*args,**kw);credits.append({'target':int(target),'updated':bool(res.get('updated')),'frames':[int(f.tick_id)for f in out.zone_event_frames]});return res
  l.learn=learn
  try:r=c.train_wave_with_neuromodulator_reward(pairs,wave_idx=wave,training_modules=('spiking','dendritic','hippocampus'),query_preparation_mode='consistent',mesh_recovery_extra_windows=0)
  finally:delattr(l,'learn');c.life.cfg.language_full_window=False
  after=owner();emit({'stage':'train','wave':wave,'schedule':[z.key for z in schedule],'ticks':after['clock']-before['clock'],'before':before,'after':after,'credits':credits,'updates':r.get('spiking_token_updates')})
  check_vocab(c,ids)
 panel('after_training');emit({'stage':'summary','status':'complete','owner':owner(),'runtime':runtime_source_sha256()})
finally:c.close()
