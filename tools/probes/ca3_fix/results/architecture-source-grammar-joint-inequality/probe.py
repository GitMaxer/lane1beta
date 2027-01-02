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
free_train_reads=[];extra_free_reads=[]
code_ids=[c.encode_text(w)[0]for w in colors]+[c.eos_token_id];assert len(set(code_ids))==5
def capture_free_train(case,cache):
 # True native free first read, no forced teacher prefix, no target masks.
 actual=[];original=c._language_token_distribution;had='_language_token_distribution'in vars(c);old=vars(c).get('_language_token_distribution')
 @functools.wraps(original)
 def capture(q,prefix,pos,*args,**kw):
  out=original(q,prefix,pos,*args,**kw)
  if int(pos)==0:
   tokens,score,f,_=out;assert tokens==ids and not prefix
   read=l.decoder_input(l.last_features).detach();W=l.w_projector;pred=(read.to(W)@W).to(score);err=float((pred-score).abs().max());event=bool(l.last_spike_nonzero);ci=[l.token_to_col[t]for t in code_ids]
   other=score.detach().clone();other[ci]=-torch.inf
   actual.append({'case':case.key,'position':0,'prefix':[],'target':case.target,'eventful':event,'feature':read.cpu().flatten().tolist(),'feature_sha':sha(read),'score_sha':sha(score),'max_dot_error':err,'known_ids':code_ids,'known_scores':score[ci].tolist()if event else None,'max_other_score':float(other.max())if event else None,'winner':int(tokens[int(score.argmax())])if event else None})
  return out
 c._language_token_distribution=capture
 try:row=free(c,case,ids,cache,recovery=1,release=True,max_tokens=3)
 finally:
  if had:setattr(c,'_language_token_distribution',old)
  else:delattr(c,'_language_token_distribution')
 assert len(actual)==1 and actual[0]['eventful']==row['full_rank'][0]['eventful']
 return row,actual[0]
def evaluate(label,items=None,collect=None):
 items=cases if items is None else items;pin=owner();actual_rows=[]
 with ExternalEvaluationBackupCache() as cache:
  for case in items:
   assert owner()==pin;preps.clear();mods.clear()
   if collect is not None and case.split=='train':
    row,actual=capture_free_train(case,cache);collect.append(actual);emit({'stage':'free_train_read','label':label,'case':case.key,'actual':actual})
   else:row=free(c,case,ids,cache,recovery=1,release=True,max_tokens=3)
   assert owner()==pin
   rec={'stage':'free','label':label,'case':case.key,'row':row,'mods':list(mods),'preps':list(preps)};actual_rows.append(rec);emit(rec)
 assert owner()==pin;emit({'stage':'state_restore','label':label,'exact':True,'owner':pin});return actual_rows
def teacher_reads(selected=None):
 # Actual native teacher forcing only on TRAIN prompts, capture exact full-vocab read and score.
 selected=[z for z in cases if z.split=='train'] if selected is None else selected;assert len(selected)==4;rows=[];pin=owner()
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
  assert owner()==pin;assert all(z['target']==(case.target if z['position']==0 else c.eos_token_id)for z in observed)
  emit({'stage':'teacher','case':case.key,'physical_ticks':result.get('measured_physical_ticks',0),'rows':observed,'exact_owner':True,'teacher_available':bool(result['available'])});rows.extend(observed)
 return rows

def fit_block(base_teacher,extra_teacher,extra_cases):
 # Only actual TRAIN free and teacher legitimate STOP support; no heldout
 # data occurs in the fit. Four taught content columns + shared EOS.
 if len(free_train_reads)!=4 or len(extra_free_reads)!=4 or len(base_teacher)!=8 or len(extra_teacher)!=8 or not all(z['eventful']and z['max_dot_error']<1e-5 for z in free_train_reads+extra_free_reads+base_teacher+extra_teacher):
  emit({'stage':'fit_gate','qualified':False,'reason':'missing_native_train_support'});return
 C0=torch.tensor([z['feature']for z in free_train_reads],dtype=torch.float64);S0=torch.tensor([z['feature']for z in base_teacher if z['position']==1],dtype=torch.float64)
 rows=free_train_reads+extra_free_reads;C=torch.tensor([z['feature']for z in rows],dtype=torch.float64);S=torch.tensor([z['feature']for z in base_teacher+extra_teacher if z['position']==1],dtype=torch.float64)
 ci=[l.token_to_col[t]for t in code_ids];colidx=torch.tensor(ci,dtype=torch.long,device=l.w_projector.device);old=l.w_projector.index_select(1,colidx).detach().clone();caps=.75*old.double().norm(dim=0)
 def null(X,v):
  _,sv,V=torch.linalg.svd(X,full_matrices=False);rank=int((sv>max(X.shape)*torch.finfo(sv.dtype).eps*sv.max()).sum());Q=V[:rank];return v-Q.T@(Q@v)
 def solve(Cv,Sv,D):
  CP=torch.stack([null(Sv,v)for v in Cv]);d=torch.linalg.pinv(CP)@D;d=torch.stack([null(Sv,d[:,i])for i in range(d.shape[1])],dim=1);err=float((Cv@d-D).abs().max());stop=float((Sv@d).abs().max());norm=d.norm(dim=0);ok=bool((norm<=caps).all()) and err<1e-6 and stop<1e-6
  return d,{'qualified':ok,'norms':norm.tolist(),'cap':caps.tolist(),'constraint_error':err,'stop_error':stop,'rank':int(torch.linalg.matrix_rank(CP))}
 def eos_desired(rs):
  d=torch.zeros((len(rs),len(code_ids)),dtype=torch.float64)
  for i,z in enumerate(rs):d[i,-1]=min(0.,z['known_scores'][code_ids.index(z['target'])]-z['known_scores'][-1]-.20)
  return d
 def joint_desired(rs):
  d=torch.zeros((len(rs),len(code_ids)),dtype=torch.float64)
  for i,z in enumerate(rs):
   k=code_ids.index(z['target']);scores=z['known_scores'];target=scores[k];eos=scores[-1];other=max(z['max_other_score'],max(scores[j]for j in range(len(code_ids)-1)if j!=k))
   raise_target=max(0.,other+.20-target,.5*max(0.,eos+.20-target));d[i,k]=raise_target;d[i,-1]=min(0.,target+raise_target-.20-eos)
  return d
 D0=eos_desired(free_train_reads);DE=eos_desired(rows);DJ=joint_desired(rows)
 base,bs=solve(C0,S0,D0);aug,aus=solve(C,S,DE);joint,js=solve(C,S,DJ)
 emit({'stage':'fit_gate','qualified':True,'variants':{'base_eos':bs,'augmented_eos':aus,'augmented_joint':js},'teacher_stop_exact':sum(z['position']==1 and z['winner']==c.eos_token_id for z in base_teacher+extra_teacher)})

 import importlib.util
 spec=importlib.util.spec_from_file_location('lane1_joint_inequality',Path(__file__).with_name('train_only_inequality.py'));solver=importlib.util.module_from_spec(spec);spec.loader.exec_module(solver)
 delta_np,ineq=solver.solve(rows,[z for z in base_teacher+extra_teacher if z['position']==1],caps.tolist())
 opt=torch.tensor(delta_np,dtype=torch.float64);emit({'stage':'inequality_gate','train_only':True,'report':ineq})
 choices=[]
 if ineq['bounded']['qualified']:
  choices.append(('joint_inequality',opt,C,S,C@opt))
  gen=torch.Generator().manual_seed(93821);cols=[]
  for j in range(len(code_ids)):
   v=null(torch.cat([C,S]),torch.randn(C.shape[1],dtype=torch.float64,generator=gen));v=v/max(float(v.norm()),1e-12)*float(opt[:,j].norm());cols.append(v)
  choices.append(('joint_norm_sham',torch.stack(cols,dim=1),C,S,torch.zeros_like(DJ)))
 if aus['qualified']:choices.append(('augmented_eos',aug,C,S,DE))
 from tools.probes.native_full_vocab_retention import digest as full_digest
 pin=owner();noW=full_digest(c,omit_W=True);mask=[j for j in range(l.w_projector.shape[1])if j not in set(ci)];other_before=sha(l.w_projector[:,mask])
 for name,d,Cv,Sv,D in choices:
  actual=old+d.to(old);actual_delta=(actual-old).double()
  emit({'stage':'fit','mode':name,'column_delta_norm':actual_delta.norm(dim=0).tolist(),'actual_continue_delta':(Cv@actual_delta).tolist(),'actual_stop_delta':(Sv@actual_delta).tolist(),'desired':D.tolist(),'delta_sha':sha(actual_delta)})
  if name=='joint_inequality':
   increments=C@actual_delta;actual_margins=[]
   for i,z in enumerate(rows):
    k=code_ids.index(z['target']);scores=torch.tensor(z['known_scores'],dtype=torch.float64)+increments[i];other=max(float(scores[j])for j in range(len(code_ids))if j!=k);actual_margins.append(float(scores[k])-max(other,z['max_other_score']))
   assert min(actual_margins)>=.20-1e-5 and float((S@actual_delta).abs().max())<1e-5 and bool((actual_delta.norm(dim=0)<=caps+1e-6).all())
   emit({'stage':'actual_inequality','minimum_margin':min(actual_margins),'margins':actual_margins,'STOP_max':float((S@actual_delta).abs().max()),'norms':actual_delta.norm(dim=0).tolist()})

  try:
   with torch.no_grad():l.w_projector.index_copy_(1,colidx,actual)
   assert full_digest(c,omit_W=True)==noW and sha(l.w_projector[:,mask])==other_before
   evaluate('fit_'+name);evaluate('extra_'+name,extra_cases)
  finally:
   with torch.no_grad():l.w_projector.index_copy_(1,colidx,old)
  assert owner()==pin;emit({'stage':'W_restore','mode':name,'exact':True})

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
 base_rows=evaluate('after_training',collect=free_train_reads);assert a.arm=='typed'
 # Actual fixed-seed historical baseline compared when available; independent owner, not a cross-run digest claim.
 import gzip
 hpath=Path(__file__).parent.parent/'architecture-source-grammar-type-bind'/f'{a.seed}-typed-results'/f'{a.seed}-typed-main.jsonl.gz'
 assert hpath.exists()
 hist=list(map(json.loads,gzip.open(hpath,'rt')));howner=hist[-1]['owner'];hs=[z for z in hist if z['stage']=='free'and z['label']=='after_training'];fields=('decision_ids','full_rank','physical_ticks','exact_eos','finish_reason');raw=sum(x['case']==y['case']and all(x['row'][k]==y['row'][k] for k in fields)for x,y in zip(base_rows,hs));gate={'W_exact':owner()['W']==howner['W'],'bank_exact':owner()['bank']==howner['bank'],'clock_exact':owner()['clock']==howner['clock'],'raw_exact':raw,'n':16};emit({'stage':'historical_owner_comparison',**gate});assert raw==16 and all(gate[k]for k in ('W_exact','bank_exact','clock_exact'))
 # Disjoint additional TRAIN framing, independent source-only anchors;
 # no original heldout cases used for fit. Preserve original prototypes.
 base_teacher=teacher_reads()
 extra_frames=('I found the {}.','They might {} it.');extra_cases=[]
 for role in (0,1):
  x,y=[c.encode_text(extra_frames[role].format(w))for w in calibration];pre=0
  while pre<min(len(x),len(y))and x[pre]==y[pre]:pre+=1
  suf=0
  while suf<min(len(x),len(y))-pre and x[-1-suf]==y[-1-suf]:suf+=1
  assert pre>0 and suf>0;templates.append({'role':role,'view':2,'left':x[:pre],'right':x[len(x)-suf:],'source_calibration':[x,y]})
 for i,w in enumerate(words):
  for role in (0,1):
   prompt=extra_frames[role].format(w)+' Tell me its code.'
   original_case=next(z for z in cases if z.split=='train'and z.assignment==i and z.role==role);assert prompt not in {z.prompt for z in cases}
   extra_cases.append(dataclasses.replace(original_case,key=f'augmentation-{i}-{role}',prompt=prompt,contrast='augmentation'))
 assert all(match(c.encode_text(z.prompt))[:2]==(z.assignment,z.role)for z in extra_cases+cases)
 emit({'stage':'source_augmentation','new_templates':templates[-2:],'cases':[dataclasses.asdict(z)|{'ids':c.encode_text(z.prompt)}for z in extra_cases],'type_prototypes_unchanged':[sha(v)for v in type_vectors]})
 evaluate('extra_before',extra_cases,collect=extra_free_reads)
 extra_teacher=teacher_reads(extra_cases);fit_block(base_teacher,extra_teacher,extra_cases);emit({'stage':'summary','status':'complete','owner':owner()})
finally:c.close()
