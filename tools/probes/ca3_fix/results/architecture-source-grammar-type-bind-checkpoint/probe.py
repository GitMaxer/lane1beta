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
p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--seed',type=int,choices=(2333,2339),required=True);p.add_argument('--arm',choices=('stock','additive','sham','typed'),required=True);a=p.parse_args()
torch.set_num_threads(1);random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed)
def emit(x):print(json.dumps(x,allow_nan=False),flush=True)
c=Flat(root=a.assets,workers=1,cpu_threads=1,seed=a.seed,cortical_shape=(4,256),speech_representation='coincidence',collect_telemetry=False)
ids=list(range(50257));l=c.spiking_language_loop;l.ensure_tokens(ids);check_vocab(c,ids)
# Same ambiguous lexical surface in two grammatical input types; actual source grammar only.
from ziwago.cognition.language.query_preparation import _ordered_bind
words,colors={2333:(('record','present'),('red','blue','tan','pink')),2339:(('object','permit'),('green','yellow','orange','purple'))}[a.seed]
frames=(('I saw the {}.','Here is the {}.'),('They will {} it.','We can {} it.'));questions=(' Report its code.',' Which code applies?')
cases=[]
for condition,view,qv in [('train',0,0),('heldout-wording',0,1),('heldout-frame',1,0),('heldout-both',1,1)]:
 split='train'if condition=='train'else 'heldout'
 for i,word in enumerate(words):
  for role in (0,1):
   target=c.encode_text(colors[2*i+role]);assert len(target)==1
   pair=f'{condition}-{i}';key=f'{pair}-{role}';prompt=frames[role][view].format(word)+questions[qv]
   cases.append(Case(key,'A',split,condition,prompt,target[0],colors[2*i+role],pair,i,role))
assert len(cases)==16 and sum(z.split=='train'for z in cases)==4 and len({z.prompt for z in cases})==16
calibration=('watch','play');templates=[]
for role in (0,1):
 for view in (0,1):
  x,y=[c.encode_text(frames[role][view].format(w))for w in calibration]
  pre=0
  while pre<min(len(x),len(y))and x[pre]==y[pre]:pre+=1
  suf=0
  while suf<min(len(x),len(y))-pre and x[-1-suf]==y[-1-suf]:suf+=1
  assert pre>0 and suf>0 and pre+suf<len(x) and pre+suf<len(y)
  templates.append({'role':role,'view':view,'left':x[:pre],'right':x[len(x)-suf:],'source_calibration':[x,y]})
assert len({tuple(t['right'][-1:])for t in templates})==1;boundary=templates[0]['right'][-1]
# Variable role span observed through two independent source fillers, no target IDs.
identity_ids=[c.encode_text(word)for word in words];assert len({tuple(x)for x in identity_ids})==2

def match(seq):
 cut=[i for i,t in enumerate(seq)if t==boundary]
 if not cut:return None
 event=seq[:cut[0]+1];matches=[]
 for t in templates:
  a0,b0=t['left'],t['right'];n=len(event)
  if n<=len(a0)+len(b0)or event[:len(a0)]!=a0 or event[n-len(b0):]!=b0:continue
  filler=event[len(a0):n-len(b0)];ids=[i for i,g in enumerate(identity_ids)if filler==g]
  if len(ids)==1:matches.append((ids[0],t['role'],filler,t['view']))
 return matches[0]if len(matches)==1 else None

def pool(seq):return normalize(torch.stack([normalize(c.get_vec64(t),dim=0)for t in seq]).mean(0),dim=0)
type_vectors=[]
for role in (0,1):
 v=[pool(t['left']+t['right'])for t in templates if t['role']==role];type_vectors.append(normalize(torch.stack(v).mean(0),dim=0))
assert all(match(c.encode_text(z.prompt))is not None for z in cases if z.split=='train')
near=['The {} was there. Report its code.'.format(words[0]),f'They mentioned {words[0]}. Report its code.',frames[0][0].format('watch')+questions[0],frames[1][0].format('play')+questions[0]]
source_fit={'templates':templates,'identity_ids':identity_ids,'type_prototype_sha':[sha(v)for v in type_vectors],'negative_preflight':[{'prompt':z,'qualified':match(c.encode_text(z))is not None}for z in near]}
mods=[];preps=[];native_prepare=c._prepare_language_query
@functools.wraps(native_prepare)
def prepare(prompt,q,*args,**kw):
 kw['query_preparation_mode']='consistent';out=native_prepare(prompt,q,*args,**kw);preps.append({'raw_sha':sha(q),'chosen_sha':sha(out[0]),'poles':[sha(v)for v in out[1]],'clock':int(c.chemistry.tick)});return out
c._prepare_language_query=prepare
original_residual=qp.prepare_ordered_residual_input
@functools.wraps(original_residual)
def colored(core,prompt,native,**kw):
 raw,r=original_residual(core,prompt,native,**kw);m=match(r['sensory_ids']);out=raw;bind_hash=None
 if m is not None:
  identity,role,filler,view=m;iv=pool(filler).to(raw);tv=type_vectors[role].to(raw);base=normalize(iv+tv,dim=0)
  rel=base
  if a.arm in ('sham','typed'):
   chosen=type_vectors[role]if a.arm=='typed'else type_vectors[0]
   bound=torch.as_tensor(_ordered_bind(torch.stack([iv,chosen.to(iv)]).detach().cpu().numpy()),dtype=raw.dtype,device=raw.device)
   rel=normalize(base+.5*normalize(bound,dim=0),dim=0);bind_hash=sha(bound)
  if a.arm!='stock':out=normalize(raw+.5*rel,dim=0)
 r['ordered_input']=out.detach().cpu().numpy().copy()
 mods.append({'qualified':m is not None,'source_match':m,'raw_ids':r['prompt_ids'],'raw_sha':sha(raw),'new_sha':sha(out),'bind_sha':bind_hash})
 return out,r
qp.prepare_ordered_residual_input=colored
original_generate=c.pure_neural_generate_response
@functools.wraps(original_generate)
def generate(*args,**kw):kw['query_preparation_mode']='consistent';return original_generate(*args,**kw)
c.pure_neural_generate_response=generate

def owner():
 r=c.dendritic_plateau_readout
 return {'digest':digest(c),'clock':int(c.chemistry.tick),'W':sha(l.w_projector),'bank':sha((r.w_ca3_attractors,r.w_ca3_sdr,r.w_ca3_salience,r.sdr_column_usage)),'ach':float(c.chemistry.s.ach)}
def evaluate(label):
 pin=owner()
 with ExternalEvaluationBackupCache() as cache:
  for case in cases:
   assert owner()==pin;preps.clear();mods.clear();row=free(c,case,ids,cache,recovery=1,release=True,max_tokens=3);assert owner()==pin
   emit({'stage':'free','label':label,'case':case.key,'row':row,'mods':list(mods),'preps':list(preps)})
 assert owner()==pin;emit({'stage':'state_restore','label':label,'exact':True,'owner':pin})
try:
 emit({'stage':'start','runtime':runtime_source_sha256(),'torch':torch.__version__,'seed':a.seed,'arm':a.arm,'cases':[dataclasses.asdict(z)|{'ids':c.encode_text(z.prompt)}for z in cases],'owner':owner(),'source_fit':source_fit})
 evaluate('initial');train=[z for z in cases if z.split=='train']
 for wave in range(1,4):
  schedule=[]
  for rep in range(3):
   for j in range(2):
    pair=train[2*j:2*j+2];reverse=((wave-1)*3+rep+j)%2==1;schedule.extend(pair[::-1]if reverse else pair)
  pairs=[TokenizedDialogPair('ask_to_test_grammar_type',c.encode_text(z.prompt),[z.target],1.,split='train')for z in schedule]
  before=owner();preps.clear();mods.clear();credit=[];original_learn=l.learn
  @functools.wraps(original_learn)
  def learn(out,target,*args,**kw):
   res=original_learn(out,target,*args,**kw);credit.append({'target':int(target),'updated':bool(res.get('updated')),'frames':[int(f.tick_id)for f in out.zone_event_frames]});return res
  l.learn=learn;c.life.cfg.language_full_window=True
  try:r=c.train_wave_with_neuromodulator_reward(pairs,wave_idx=wave,training_modules=('spiking','dendritic','hippocampus'),query_preparation_mode='consistent',mesh_recovery_extra_windows=0)
  finally:delattr(l,'learn');c.life.cfg.language_full_window=False
  after=owner();emit({'stage':'train','wave':wave,'schedule':[z.key for z in schedule],'ticks':after['clock']-before['clock'],'before':before,'after':after,'credits':credit,'updates':r.get('spiking_token_updates'),'mods':list(mods),'preps':list(preps)})
  check_vocab(c,ids)
 evaluate('after_training');emit({'stage':'summary','status':'complete','owner':owner()})
finally:c.close()
