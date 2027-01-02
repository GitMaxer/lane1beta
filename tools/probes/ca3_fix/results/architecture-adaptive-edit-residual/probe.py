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
p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--seed',type=int,choices=(2293,2297),required=True);p.add_argument('--arm',choices=('prototype','residual','sham'),required=True);a=p.parse_args()
torch.set_num_threads(1);random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed)
def emit(x):print(json.dumps(x,allow_nan=False),flush=True)
c=Flat(root=a.assets,workers=1,cpu_threads=1,seed=a.seed,cortical_shape=(4,256),speech_representation='coincidence',collect_telemetry=False)
ids=list(range(50257));l=c.spiking_language_loop;l.ensure_tokens(ids);check_vocab(c,ids)
import os,re,collections
families,colors={2293:((('carry','carrying','carried','carries'),('create','creating','created','creates')),('red','blue')),2297:((('study','studying','studied','studies'),('close','closing','closed','closes')),('tan','pink'))}[a.seed]
templates=('The label reads {}. Report the code.','I see {}. What is its code?')
cases=[]
for condition,forms,view in [('train',(0,1),0),('heldout-wording',(0,1),1),('heldout-form',(2,3),0),('heldout-both',(2,3),1)]:
 split='train'if condition=='train'else 'heldout'
 for i in forms:
  for j,family in enumerate(families):
   w=family[i];answer=colors[j];target=c.encode_text(answer);assert len(target)==1
   pair=f'{condition}-{i}';key=f'{pair}-{j}'
   cases.append(Case(key,'A',split,condition,templates[view].format(w),target[0],answer,pair,j,view))
assert len(cases)==16 and sum(z.split=='train'for z in cases)==4
# Independent source-only edit patterns: base -> forms. No target, no heldout family words in fit.
calibration=(('try','trying','tried','tries'),('save','saving','saved','saves'),('pack','packing','packed','packs'))
rules=set();suffixes=set()
for group in calibration:
 base=group[0];common=os.path.commonprefix(group)
 suffixes.update(w[len(common):]for w in group)
 for slot,word in enumerate(group):
  shared=os.path.commonprefix((base,word));rules.add((slot,base[-1],base[len(shared):],word[len(shared):]))
rules=sorted(rules);suffixes=sorted(suffixes)
training_sources=[tuple(g[:2])for g in families];stems=[os.path.commonprefix(g)for g in training_sources];bases=[g[0]for g in training_sources]
assert len(set(stems))==len(set(bases))==2
# Rule-derived finite dictionary, exact reversible surface provenance. Ambiguous forms abstain.
generated=collections.defaultdict(list)
for i,base in enumerate(bases):
 # Calibration lesson ordinal gives source transformation class, not answer labels.
 # Match observed terminal character first; otherwise only unanimously supported map.
 for slot in range(len(calibration[0])):
  candidates=[r for r in rules if r[0]==slot and (not r[2]or base.endswith(r[2]))]
  matched=[r for r in candidates if r[1]==base[-1]]
  edits={(r[2],r[3])for r in (matched or candidates)}
  if len(edits)!=1:continue
  old,new=next(iter(edits));word=(base[:-len(old)]if old else base)+new
  generated[word].append({'family':i,'base':base,'source_slot':slot,'ending_support':bool(matched),'remove':old,'append':new})
 for word in training_sources[i]:generated[word].append({'family':i,'base':base,'source':'observed train'})
def transducer(w):
 matches={x['family']for x in generated.get(w,[])};return next(iter(matches))if len(matches)==1 else None
def prefix(w):
 matches=[i for i,s in enumerate(stems)if w.startswith(s)and w[len(s):]in suffixes];return matches[0]if len(matches)==1 else None
assert all(transducer(w)==i for i,g in enumerate(training_sources)for w in g)
def word_vec(w):return normalize(torch.stack([normalize(c.get_vec64(t),dim=0)for t in c.encode_text(w)]).mean(0),dim=0)
prototypes=[normalize(torch.stack([word_vec(w)for w in group]).mean(0),dim=0)for group in training_sources]
# Nonfamily near strings, specified before fit, to audit false type admission.
near={2293:('carrier','carriage','creative','creation','carryover'),2297:('student','studious','closure','closet','studyroom')}[a.seed]
source_fit={'calibration':calibration,'rules':rules,'suffixes':suffixes,'training_sources':training_sources,'stems':stems,'bases':bases,'prototypes':[sha(v)for v in prototypes],'dictionary':dict(generated),'negative_preflight':[{'word':w,'prefix':prefix(w),'transducer':transducer(w),'bpe':c.encode_text(w)}for w in near]}
mods=[];preps=[];native_prepare=c._prepare_language_query
@functools.wraps(native_prepare)
def prepare(prompt,q,*args,**kw):
 kw['query_preparation_mode']='consistent';out=native_prepare(prompt,q,*args,**kw);preps.append({'raw_sha':sha(q),'chosen_sha':sha(out[0]),'poles':[sha(v)for v in out[1]],'clock':int(c.chemistry.tick)});return out
c._prepare_language_query=prepare
original_residual=qp.prepare_ordered_residual_input
@functools.wraps(original_residual)
def colored(core,prompt,native,**kw):
 raw,r=original_residual(core,prompt,native,**kw);words=re.findall(r'[A-Za-z]+',core.decode_tokens(r['sensory_ids']).lower());qualifier=transducer
 matches=[(w,i)for w in words if (i:=qualifier(w))is not None];support=len(matches)==1
 out=raw;word=None;idx=None;delta_norm=None;applied_norm=None;delta_hash=None
 if support:
  word,idx=matches[0];surface=word_vec(word).to(raw);proto=prototypes[idx].to(raw)
  residual=proto-surface;delta_norm=float(residual.norm());delta_hash=sha(residual)
  delta=proto if a.arm=='prototype'else residual if a.arm=='residual'else residual.roll(17,0)
  # Actual BPE ordered raw identity retained; only a bounded family-minus-surface residual, or equal-norm rotated sham.
  applied_norm=float(delta.norm());out=normalize(raw+.25*delta,dim=0)
 r['ordered_input']=out.detach().cpu().numpy().copy()
 mods.append({'qualified':support,'arm':a.arm,'raw_sha':sha(raw),'new_sha':sha(out),'source_word':word,'family':idx,'raw_ids':r['prompt_ids'],'surface_bpe':c.encode_text(word)if support else None,'provenance':generated.get(word,[])if support else [],'prefix_support':[(w,i)for w in words if (i:=prefix(w))is not None],'transducer_support':[(w,i)for w in words if (i:=transducer(w))is not None],'delta_norm':delta_norm,'applied_norm':applied_norm,'delta_sha':delta_hash})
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
  pairs=[TokenizedDialogPair('ask_to_test_edit_transducer',c.encode_text(z.prompt),[z.target],1.,split='train')for z in schedule]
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
