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
 # actual train teacher STOP; source cues only, no heldout labels.
 def read_stop(case):
  original=c._language_token_distribution;had='_language_token_distribution'in vars(c);old_attr=vars(c).get('_language_token_distribution');observed=[]
  @functools.wraps(original)
  def capture_stop(q,prefix,pos,*args,**kw):
   if int(pos)==1:kw['mesh_recovery_extra_windows']=1
   out=original(q,prefix,pos,*args,**kw)
   if int(pos)==1:
    tokens,score,f0,_=out;assert tokens==ids and list(prefix)==[case.target];read=l.decoder_input(l.last_features).detach();W=l.w_projector;predscore=(read.to(W)@W).to(score);ixs=[l.token_to_col[t]for t in code_cols];other=score.detach().clone();other[ixs]=-torch.inf;e=ixs[-1];eo=score.detach().clone();eo[e]=-torch.inf
    observed.append({'case':case.key,'target':c.eos_token_id,'known_ids':code_cols,'known_scores':[float(score[i])for i in ixs],'max_other_score':float(other.max()),'eventful':bool(l.last_spike_nonzero),'feature':read.cpu().flatten().tolist(),'feature_sha':sha(read),'dot_error':float((predscore-score).abs().max()),'winner':int(tokens[int(score.argmax())])if l.last_spike_nonzero else None,'EOS_margin':float(score[e]-eo.max())if l.last_spike_nonzero else None})
   return out
  c._language_token_distribution=capture_stop
  try:ret=c.teacher_forced_likelihood(case.prompt,case.color,native_trace_diagnostics=True)
  finally:
   if had:setattr(c,'_language_token_distribution',old_attr)
   else:delattr(c,'_language_token_distribution')
  return observed,ret.get('measured_physical_ticks',0)
 pin=owner();stops=[]
 for case in base:
  ob,ticks=read_stop(case);assert owner()==pin;emit({'stage':'teacher_stop','case':case.key,'rows':ob,'physical_ticks':ticks,'exact_owner':True});stops.extend(ob)
 qualified=len(train_reads)==len(stops)==4 and all(z['eventful']and z['dot_error']<1e-5 for z in train_reads+stops)
 if not qualified:emit({'stage':'fit_gate','qualified':False,'reason':'missing_native_train_or_STOP'})
 else:
  import importlib.util
  sp=importlib.util.spec_from_file_location('lane1_source_code_margin',Path(__file__).with_name('train_only_inequality.py'));solver=importlib.util.module_from_spec(sp);sp.loader.exec_module(solver)
  ix_cols=[l.token_to_col[t]for t in code_cols];idx=torch.tensor(ix_cols,dtype=torch.long,device=l.w_projector.device);oldW=l.w_projector.index_select(1,idx).detach().clone();caps=.75*oldW.double().norm(dim=0)
  # Prespecified: preserve old exact genuine STOP scores when all four EOS winners;
  # otherwise train both legitimate phases to margin (do not preserve wrong logits).
  good=sum(z['winner']==c.eos_token_id for z in stops);samples=train_reads+stops;C=torch.tensor([z['feature']for z in samples],dtype=torch.float64)
  delta_np,g=solver.solve(train_reads,stops,caps.tolist(),margin=.10)if good==4 else solver.solve(samples,[],caps.tolist(),margin=.10)
  delta=torch.tensor(delta_np,dtype=torch.float64);emit({'stage':'fit_gate','qualified':True,'margin_gate':g,'teacher_STOP_correct':good,'preserve_exact_STOP':good==4})
  if g['bounded']['qualified']:
   choices=[('capacity_margin',delta)]
   gen=torch.Generator().manual_seed(93821);_,sv,V=torch.linalg.svd(C,full_matrices=False);rk=int((sv>max(C.shape)*torch.finfo(sv.dtype).eps*sv.max()).sum());Q=V[:rk];sh=[]
   for i in range(len(code_cols)):
    v=torch.randn(C.shape[1],dtype=torch.float64,generator=gen);v=v-Q.T@(Q@v);sh.append(v/max(float(v.norm()),1e-12)*float(delta[:,i].norm()))
   choices.append(('norm_sham',torch.stack(sh,dim=1)))
   noW=digest(c,omit_W=True);mask=[j for j in range(l.w_projector.shape[1])if j not in set(ix_cols)];otherW=sha(l.w_projector[:,mask])
   for mode,dd in choices:
    newW=oldW+dd.to(oldW);actual=(newW-oldW).double();scores=C@actual;margins=[]
    for ii,z in enumerate(samples):
     k=code_cols.index(z['target']);ss=torch.tensor(z['known_scores'],dtype=torch.float64)+scores[ii];margins.append(float(ss[k])-max(z['max_other_score'],max(float(ss[j])for j in range(len(code_cols))if j!=k)))
    if mode=='capacity_margin':
     assert min(margins[:4])>=.10-1e-5 and bool((actual.norm(dim=0)<=caps+1e-6).all())
     if good==4:assert float(scores[4:].abs().max())<1e-5
     else:assert min(margins[4:])>=.10-1e-5
    emit({'stage':'fit','mode':mode,'actual_norms':actual.norm(dim=0).tolist(),'actual_continue_margins':margins[:4],'actual_STOP_margins':margins[4:],'actual_STOP_score_delta_max':float(scores[4:].abs().max()),'delta_sha':sha(actual)})
    try:
     with torch.no_grad():l.w_projector.index_copy_(1,idx,newW)
     assert digest(c,omit_W=True)==noW and sha(l.w_projector[:,mask])==otherW
     evaluate('fit_'+mode);installed=owner()
     for case in base:
      ob,ticks=read_stop(case);assert owner()==installed;emit({'stage':'teacher_stop_after','mode':mode,'case':case.key,'rows':ob,'physical_ticks':ticks,'exact_owner':True})
    finally:
     with torch.no_grad():l.w_projector.index_copy_(1,idx,oldW)
    assert owner()==pin;emit({'stage':'W_restore','mode':mode,'exact':True})
 emit({'stage':'summary','status':'complete','owner':owner()})
finally:c.close()
