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
p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--seed',type=int,choices=(2237,2239),required=True);p.add_argument('--arm',choices=('neutral','sham','color'),required=True);a=p.parse_args()
torch.set_num_threads(1);random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed)
def emit(x):print(json.dumps(x,allow_nan=False),flush=True)
c=Flat(root=a.assets,workers=1,cpu_threads=1,seed=a.seed,cortical_shape=(4,256),speech_representation='coincidence',collect_telemetry=False)
ids=list(range(50257));l=c.spiking_language_loop;l.ensure_tokens(ids);check_vocab(c,ids)
import os,re
families,colors={
 2237:((('work','working','worked','worker'),('search','searching','searched','searcher')),('red','blue')),
 2239:((('clean','cleaning','cleaned','cleaner'),('train','training','trained','trainer')),('tan','pink'))}[a.seed]
levels=(.4,.6)
context_mode='continuous';transport_mode='stock';transport_receipt=None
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

# Actual source-only paired framing calibration on unrelated filler words.
# Derive reversible exact BPE anchors, never response IDs or target labels.
source_templates=[];source_frames=(*templates,'I notice {}. Name the value.')
for view,frame in enumerate(source_frames):
 refs=[]
 for w in ('pack','like'):
  seq=c.encode_text(frame.format(w));span=c.encode_text(w);ij=[i for i in range(len(seq)-len(span)+1)if seq[i:i+len(span)]==span];assert len(ij)==1
  i=ij[0];refs.append((seq[:i],seq[i+len(span):],seq))
 assert refs[0][:2]==refs[1][:2]
 left,right=refs[0][:2];assert left and right
 source_templates.append({'view':view,'left':left,'right':right,'calibration_ids':[x[2]for x in refs]})
def source_transport(seq):
 matches=[]
 for t in source_templates[:2]:
  l0,r0=t['left'],t['right']
  if len(seq)>len(l0)+len(r0)and seq[:len(l0)]==l0 and seq[-len(r0):]==r0:
   span=seq[len(l0):-len(r0)];word=c.decode_tokens(span).strip().lower()
   if qualified(word)is not None and c.encode_text(word)==span:matches.append((t['view'],span,word))
 if len(matches)!=1:return {'qualified':False,'original_ids':seq}
 view,span,word=matches[0]
 target=2 if transport_mode=='third' else 0
 chosen=source_templates[target]['left']+span+source_templates[target]['right'] if view==1 else seq
 assert c.encode_text(c.decode_tokens(chosen))==chosen
 return {'qualified':True,'view':view,'original_ids':seq,'surface_span':span,'word':word,'transported_ids':chosen,'source_only':True,'mode':transport_mode}
assert all(source_transport(c.encode_text(z.prompt))['qualified']for z in cases)
# Only actual chemistry value drives modulation; intervention schedule does not
# enter the cue except by setting the actual state before each query prep.
active_level=None;mods=[];preps=[]
native_prepare=c._prepare_language_query
@functools.wraps(native_prepare)
def prepare(prompt,q,*args,**kw):
 global transport_receipt
 assert active_level is not None
 c.chemistry.s.ach=float(active_level)
 before=int(c.chemistry.tick)
 kw['query_preparation_mode']='consistent'
 prior=transport_receipt;receipt=source_transport(c.encode_text(prompt));transport_receipt=receipt
 if transport_mode in ('full','third') and receipt['qualified'] and receipt['view']==1:prompt=c.decode_tokens(receipt['transported_ids'])
 try:out=native_prepare(prompt,q,*args,**kw)
 finally:transport_receipt=prior
 preps.append({'actual_ach_at_prep':active_level,'after_ach':float(c.chemistry.s.ach),'raw_sha':sha(q),'chosen_sha':sha(out[0]),'poles':[sha(v)for v in out[1]],'clock_before':before,'clock_after':int(c.chemistry.tick),'transport':receipt,'native_routed_text_ids':c.encode_text(prompt)})
 return out
c._prepare_language_query=prepare
original_residual=qp.prepare_ordered_residual_input
@functools.wraps(original_residual)
def colored(core,prompt,native,**kw):
 receipt=transport_receipt
 if receipt is not None and receipt['qualified']and receipt['view']==1 and transport_mode=='sensory':
  kw['token_ids']=receipt['transported_ids']
 raw,r=original_residual(core,prompt,native,**kw)
 if receipt is not None:r['prompt_ids']=receipt['original_ids'] # provenance; actual sensory ids retained independently
 ach=float(core.chemistry.s.ach)
 q=max(-1.,min(1.,(ach-.5)/.1))
 if context_mode=='saturated':q=1. if ach>.5 else -1. if ach<.5 else 0.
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
 mods.append({'ach':ach,'context_mode':context_mode,'beta':beta,'raw_sha':sha(raw),'new_sha':sha(new),'input_ids':r['prompt_ids'],'identity_supported':supported,'source_identity':seen[0]if supported else None,'actual_sensory_ids':r['sensory_ids'],'transport_mode':transport_mode})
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
# Read-only actual first decoder distribution observer; fixed taught code IDs are measured, never used to choose output.
code_ids=[c.encode_text(w)[0]for w in colors];assert len(set(code_ids))==2

def physical_read(case,cache):
 actual=[];orig=c._language_token_distribution;had='_language_token_distribution'in vars(c);old=vars(c).get('_language_token_distribution')
 @functools.wraps(orig)
 def observed(q,prefix,pos,*args,**kw):
  out=orig(q,prefix,pos,*args,**kw)
  if int(pos)==0:
   tokens,scores,frames,_=out;assert tokens==ids;cols=[l.token_to_col[t]for t in code_ids];read=l.decoder_input(l.last_features).detach();W=l.w_projector[:,cols].detach();pred=(read.to(W)@W).detach();actual_scores=scores[cols].detach();available=bool(l.last_spike_nonzero)
   actual.append({'read':read.cpu().flatten().tolist(),'read_sha':sha(read),'W_pair_sha':sha(W),'W_difference':(W[:,0]-W[:,1]).cpu().tolist(),'code_ids':code_ids,'actual_scores':actual_scores.cpu().tolist(),'actual_contrast':float(actual_scores[0]-actual_scores[1]),'detached_pair_dot':pred.cpu().tolist(),'dot_max_error':float((pred.to(actual_scores)-actual_scores).abs().max()),'eventful':available,'frame_ticks':[int(f.tick_id)for f in frames.zone_event_frames],'actual_winner':int(tokens[int(scores.argmax())])if available else None})
  return out
 c._language_token_distribution=observed
 try:row=free(c,case,ids,cache,recovery=1,release=True,max_tokens=3)
 finally:
  if had:setattr(c,'_language_token_distribution',old)
  else:delattr(c,'_language_token_distribution')
 assert len(actual)==1 and actual[0]['eventful']==row['full_rank'][0]['eventful'];return row,actual[0]

def evaluate(label,panel_levels=levels):
 global active_level,l
 panel_owner=owner();panel_rows=[]
 for ctx in (0,1):
  pin=owner();snapshot=c.export_runtime_state();rng=(random.getstate(),np.random.get_state(),torch.get_rng_state())
  active_level=panel_levels[ctx];c.chemistry.s.ach=active_level;installed=owner()
  try:
   with ExternalEvaluationBackupCache() as cache:
    for case in [z for z in cases if z.role==ctx]:
     assert owner()==installed
     preps.clear();mods.clear()
     r,physical=physical_read(case,cache)
     assert owner()==installed
     rec={'stage':'free','label':label,'context_mode':context_mode,'ctx':ctx,'case':case.key,'row':r,'mods':list(mods),'preps':list(preps),'actual_first_read':physical};panel_rows.append(rec);emit(rec)
  finally:
   c.load_runtime_state(snapshot,remove_missing_attributes=True);l=c.spiking_language_loop
   random.setstate(rng[0]);np.random.set_state(rng[1]);torch.set_rng_state(rng[2]);active_level=None
  assert owner()==pin;emit({'stage':'state_restore','label':label,'ctx':ctx,'exact':True,'owner':pin})
 assert owner()==panel_owner;return panel_rows
try:
 emit({'stage':'start','runtime':runtime_source_sha256(),'torch':torch.__version__,'seed':a.seed,'arm':a.arm,'cases':[dataclasses.asdict(z)|{'ids':c.encode_text(z.prompt)}for z in cases],'owner':owner(),'levels':levels,'source_fit':source_fit,'source_templates':source_templates})
 import gzip
 hpath=Path(__file__).parent.parent/'architecture-ach-type-moderate'/f'{a.seed}-color-results'/f'{a.seed}-color-main.jsonl.gz';hist=list(map(json.loads,gzip.open(hpath,'rt')));assert a.arm=='color';initial=owner();hinit=hist[0]['owner'];assert all(initial[k]==hinit[k]for k in ('W','bank','clock','ach'))
 ini=evaluate('initial');prior=[z for z in hist if z['stage']=='free'and z['label']=='initial'];assert len(ini)==len(prior)==32;exact=sum(x['case']==y['case']and x['row']==y['row']for x,y in zip(ini,prior));emit({'stage':'initial_gate','raw_exact':exact,'n':32,'independent_digest_equal':initial['digest']==hinit['digest']});assert exact==32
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
 # Same actual chemistry, unchanged learned owner. Only source framing of
 # qualified alternate view changes; canonical original controls untouched.
 for transport_mode in (('sensory','full','third')if a.seed==2237 else ('third','full','sensory')):
  evaluate('cross_'+transport_mode)
 transport_mode='stock';evaluate('cross_return')
 emit({'stage':'summary','status':'complete','owner':owner()})
finally:c.close()
