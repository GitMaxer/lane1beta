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
free_train_reads=[]
def evaluate(label):
 pin=owner()
 with ExternalEvaluationBackupCache() as cache:
  for case in cases:
   assert owner()==pin;preps.clear();mods.clear();captured=[]
   if label=='after_training' and case.split=='train':
    original=c._language_token_distribution;had='_language_token_distribution'in vars(c);old=vars(c).get('_language_token_distribution')
    @functools.wraps(original)
    def capture(q,prefix,pos,*args,**kw):
     out=original(q,prefix,pos,*args,**kw)
     if int(pos)==0:
      tokens,score,f,_=out;assert tokens==ids and not prefix
      read=l.decoder_input(l.last_features).detach();W=l.w_projector;pred=(read.to(W)@W).to(score);err=float((pred-score).abs().max());event=bool(l.last_spike_nonzero);tc=l.token_to_col[case.target];ec=l.token_to_col[c.eos_token_id]
      captured.append({'case':case.key,'position':0,'prefix':[],'target':case.target,'eventful':event,'feature':read.cpu().flatten().tolist(),'feature_sha':sha(read),'score_sha':sha(score),'max_dot_error':err,'obs_target':float(score[tc])if event else None,'obs_eos':float(score[ec])if event else None,'winner':int(tokens[int(score.argmax())])if event else None})
     return out
    c._language_token_distribution=capture
    try:row=free(c,case,ids,cache,recovery=1,release=True,max_tokens=3)
    finally:
     if had:setattr(c,'_language_token_distribution',old)
     else:delattr(c,'_language_token_distribution')
    assert len(captured)==1 and captured[0]['eventful']==row['full_rank'][0]['eventful']
    free_train_reads.extend(captured);emit({'stage':'free_train_read','case':case.key,'actual':captured[0]})
   else:row=free(c,case,ids,cache,recovery=1,release=True,max_tokens=3)
   assert owner()==pin
   emit({'stage':'free','label':label,'case':case.key,'row':row,'mods':list(mods),'preps':list(preps)})
 assert owner()==pin;emit({'stage':'state_restore','label':label,'exact':True,'owner':pin})
def teacher_reads():
 # Actual native teacher forcing only on TRAIN prompts, capture exact full-vocab read and score.
 selected=[z for z in cases if z.split=='train'];assert len(selected)==4;rows=[];pin=owner()
 for case in selected:
  original=c._language_token_distribution;had='_language_token_distribution'in vars(c);old=vars(c).get('_language_token_distribution');observed=[]
  @functools.wraps(original)
  def capture(q,prefix,pos,*args,**kw):
   out=original(q,prefix,pos,*args,**kw);tokens,score,f,_=out;assert tokens==ids and int(pos)in(0,1)
   read=l.decoder_input(l.last_features).detach();W=l.w_projector;pred=(read.to(W)@W).to(score);err=float((pred-score).abs().max());event=bool(l.last_spike_nonzero)
   target=case.target if int(pos)==0 else c.eos_token_id;tc=l.token_to_col[target];ec=l.token_to_col[c.eos_token_id]
   other=score.detach().clone();other[ec]=-torch.inf;max_content=float(other.max());winner=int(tokens[int(score.argmax())])if event else None
   rec={'case':case.key,'position':int(pos),'prefix':list(prefix),'target':int(target),'eventful':event,'feature':read.cpu().flatten().tolist(),'feature_sha':sha(read),'score_sha':sha(score),'max_dot_error':err,'obs_target':float(score[tc])if event else None,'obs_eos':float(score[ec])if event else None,'obs_max_non_eos':max_content if event else None,'winner':winner,'frame_ticks':[int(x.tick_id)for x in f.zone_event_frames]}
   observed.append(rec);return out
  setattr(c,'_language_token_distribution',capture)
  try:result=c.teacher_forced_likelihood(case.prompt,case.color,native_trace_diagnostics=True)
  finally:
   if had:setattr(c,'_language_token_distribution',old)
   else:delattr(c,'_language_token_distribution')
  assert owner()==pin and len(observed)==2 and result['available'];assert [z['target']for z in observed]==[case.target,c.eos_token_id]
  emit({'stage':'teacher','case':case.key,'physical_ticks':result['measured_physical_ticks'],'rows':observed,'exact_owner':True});rows.extend(observed)
 return rows

def fit_eos(rows):
 assert len(rows)==8 and len(free_train_reads)==4;qualified=all(z['eventful']and z['max_dot_error']<1e-5 for z in rows+free_train_reads)
 if not qualified:emit({'stage':'fit_gate','qualified':False,'reason':'missing_native_teacher_or_dot'});return
 stop=[z for z in rows if z['position']==1];cont=[z for z in rows if z['position']==0];assert len(stop)==len(cont)==4
 ec=l.token_to_col[c.eos_token_id];old=l.w_projector[:,ec].detach().clone();C=torch.tensor([z['feature']for z in cont],dtype=torch.float64);S=torch.tensor([z['feature']for z in stop],dtype=torch.float64)
 # Match actual train FREE content geometry, versus actual teacher content
 # geometry, with the same legitimate teacher STOP read constraints.
 FC=torch.tensor([z['feature']for z in free_train_reads],dtype=torch.float64)
 assert [z['case']for z in cont]==[z['case']for z in free_train_reads]
 desired=torch.tensor([min(0.,z['obs_target']-z['obs_eos']-.20)for z in cont],dtype=torch.float64)
 fd=torch.tensor([min(0.,z['obs_target']-z['obs_eos']-.20)for z in free_train_reads],dtype=torch.float64)
 def null(X,v):
  _,sv,V=torch.linalg.svd(X,full_matrices=False);rank=int((sv>max(X.shape)*torch.finfo(sv.dtype).eps*sv.max()).sum());Q=V[:rank];return v-Q.T@(Q@v)
 def solve(C0,d0):
  CP=torch.stack([null(S,v)for v in C0]);required=null(S,torch.linalg.pinv(CP)@d0)
  return required,{'norm':float(required.norm()),'max_continue_constraint_error':float((C0@required-d0).abs().max()),'max_stop_constraint_error':float((S@required).abs().max()),'projected_singular_values':torch.linalg.svdvals(CP).tolist()}
 td,ts=solve(C,desired);free_delta,fs=solve(FC,fd);cap=.75*float(old.double().norm())
 def feasible(st):return st['norm']<=cap and st['max_continue_constraint_error']<1e-6 and st['max_stop_constraint_error']<1e-6
 qualified=feasible(ts) and feasible(fs)
 emit({'stage':'fit_gate','qualified':qualified,'teacher_stop_exact':sum(z['winner']==c.eos_token_id for z in stop),'cap':cap,'teacher':ts,'actual_free_train':fs,'teacher_desired':desired.tolist(),'free_desired':fd.tolist()})
 if not qualified:return
 rng=torch.Generator().manual_seed(93821);sham=null(torch.cat([C,FC,S]),torch.randn(C.shape[1],dtype=torch.float64,generator=rng));sham=sham/max(float(sham.norm()),1e-12)*float(free_delta.norm())
 from tools.probes.native_full_vocab_retention import digest as full_digest
 pin=owner();noW=full_digest(c,omit_W=True);other_before=sha(torch.cat((l.w_projector[:,:ec],l.w_projector[:,ec+1:]),dim=1))
 for mode,d in [('teacher_fit',td),('free_train_fit',free_delta),('norm_sham',sham)]:
  applied=d.to(old);actual=old+applied;measured=(actual-old).double();emit({'stage':'fit','mode':mode,'delta_norm':float(measured.norm()),'continue_delta':(C@measured).tolist(),'stop_delta':(S@measured).tolist(),'desired':desired.tolist(),'actual_free_train_delta':(FC@measured).tolist(),'actual_free_train_desired':fd.tolist(),'actual_free_train_floor_met':sum(float(z['obs_target']-z['obs_eos'])-float(x)>=.20-1e-5 for z,x in zip(free_train_reads,FC@measured)),'delta_sha':sha(measured),'first_content_floor_met':sum(float(z['obs_target']-z['obs_eos'])-float(x)>=.20-1e-5 for z,x in zip(cont,C@measured))})
  try:
   with torch.no_grad():l.w_projector[:,ec].copy_(actual)
   assert full_digest(c,omit_W=True)==noW and sha(torch.cat((l.w_projector[:,:ec],l.w_projector[:,ec+1:]),dim=1))==other_before
   evaluate('eos_'+mode)
  finally:
   with torch.no_grad():l.w_projector[:,ec].copy_(old)
  assert owner()==pin;emit({'stage':'W_restore','mode':mode,'exact':True})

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
 evaluate('after_training');assert a.arm=='typed'
 # Actual fixed-seed historical baseline compared when available; independent owner, not a cross-run digest claim.
 import gzip
 hpath=Path(__file__).parent.parent/'architecture-source-grammar-type-bind'/f'{a.seed}-typed-results'/f'{a.seed}-typed-main.jsonl.gz'
 if hpath.exists():
  hist=list(map(json.loads,gzip.open(hpath,'rt')));howner=hist[-1]['owner'];emit({'stage':'historical_owner_comparison','W_exact':owner()['W']==howner['W'],'bank_exact':owner()['bank']==howner['bank'],'clock_exact':owner()['clock']==howner['clock']})
 fit_eos(teacher_reads());emit({'stage':'summary','status':'complete','owner':owner()})
finally:c.close()
