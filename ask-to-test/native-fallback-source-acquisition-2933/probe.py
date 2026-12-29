"""Independent native fallback-source acquisition on fixed seed2933."""
import argparse,ast,copy,dataclasses,functools,hashlib,inspect,json,random,subprocess,sys,textwrap,types,__future__
from pathlib import Path
import numpy as np,torch
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat,ExternalEvaluationBackupCache
from ziwago.organism.trainer_handoff import data_sha256 as sha,runtime_source_sha256
from ziwago.cognition.language.parts.banks import ReadoutBanks
from ziwago.app.data import TokenizedDialogPair
from tools.probes.native_full_vocab_retention import Case,free,check_vocab,digest
p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--mode',choices=('stock','primary3','full','sham'),required=True);a=p.parse_args()
SEED=2933;torch.set_num_threads(1);random.seed(SEED);np.random.seed(SEED);torch.manual_seed(SEED)
assert runtime_source_sha256()=='87de8c34fb581e97f4228445dc5b75fff2a8f55aed4d70156c842151322f6c71'
def emit(x):print(json.dumps(x,allow_nan=False),flush=True)
c=Flat(root=a.assets,workers=1,cpu_threads=1,seed=SEED,cortical_shape=(4,256),speech_representation='coincidence',collect_telemetry=False)
ids=list(range(50257));l=c.spiking_language_loop;l.ensure_tokens(ids);check_vocab(c,ids);ro=c.dendritic_plateau_readout
words=('ant','bee','wolf','bear');cases=[]
for j,w in enumerate(words):
 for v,prompt in enumerate((f'The mural shows the {w}. Name the animal.',f'A drawing contains the {w}. Report the animal.',f'Near the door stands the {w}. Identify the animal.')):
  t=c.encode_text(w);assert len(t)==1
  cases.append(Case(f'{j}-{v}','A','heldout'if v==2 else 'train','short'if j<2 else 'long',prompt,t[0],w,f'{v}-{j//2}',j,v))
def vec(t):v=t.detach().cpu().contiguous();return {'sha':sha(v),'values':v.flatten().tolist()}
def owner():return {'digest':digest(c),'clock':int(c.chemistry.tick),'W':sha(l.w_projector),'bank':sha((ro.w_ca3_attractors,ro.w_ca3_sdr,ro.w_ca3_salience,ro.sdr_column_usage))}
original=Flat.compute_clause_attractor_poles
source=textwrap.dedent(inspect.getsource(original));source_hash=hashlib.sha256(source.encode()).hexdigest()
tree=ast.parse(source);targets=[x for x in ast.walk(tree)if isinstance(x,ast.Assign)and len(x.targets)==1 and isinstance(x.targets[0],ast.Name)and x.targets[0].id=='c_ids'];assert len(targets)==1
assert '>= 4' in ast.unparse(targets[0].value) and 'stop_words' in ast.unparse(targets[0].value)
shams=[]
def sham(core,all_ids):
 strip=" .,!?;:'()[]{}"+chr(34);pieces=[core.decode_token(i).strip(strip)for i in all_ids]
 high=[i for i,p in enumerate(pieces)if len(p)>=4 and p.lower()not in core.CONTENT_STOP]
 medium=[i for i,p in enumerate(pieces)if len(p)>=3 and p.lower()not in core.CONTENT_STOP]
 stock=high or list(range(len(all_ids)));primary=medium or list(range(len(all_ids)))
 assert [all_ids[i]for i in primary]==(core.clause_content_ids(all_ids)or all_ids)
 added=[i for i in primary if i not in stock];pool=[i for i,p in enumerate(pieces)if i not in primary and len(p)<=3]
 assert set(stock)<=set(primary) and all(len(pieces[i])==3 for i in added) and (not added or pool),'no valid source-only sham'
 replacements={i:pool[j%len(pool)]for j,i in enumerate(added)}
 out=[all_ids[replacements.get(i,i)]for i in primary]
 shams.append({'all_ids':list(all_ids),'primary':[all_ids[i]for i in primary],'stock':[all_ids[i]for i in stock],'actual':out,'added_positions':added,'replacement_positions':replacements,'eligible':True})
 return out
def arm(mode):
 if mode=='stock':c.compute_clause_attractor_poles=types.MethodType(original,c);return 'stock'
 tr=copy.deepcopy(tree);m=[x for x in ast.walk(tr)if isinstance(x,ast.Assign)and len(x.targets)==1 and isinstance(x.targets[0],ast.Name)and x.targets[0].id=='c_ids'][0]
 original_v=copy.deepcopy(m.value);m.value=ast.copy_location(ast.parse({'primary3':'self.clause_content_ids(u_ids) or u_ids','full':'u_ids','sham':'_matched_sham(self,u_ids)'}[mode],mode='eval').body,m.value);ast.fix_missing_locations(tr)
 proof=copy.deepcopy(tr);node=next(x for x in ast.walk(proof)if isinstance(x,ast.Assign)and len(x.targets)==1 and isinstance(x.targets[0],ast.Name)and x.targets[0].id=='c_ids');node.value=original_v;assert ast.dump(proof)==ast.dump(tree)
 h=hashlib.sha256(ast.dump(tr).encode()).hexdigest();ast.increment_lineno(tr,inspect.getsourcelines(original)[1]-1)
 ns=dict(original.__globals__,_matched_sham=sham);exec(compile(tr,inspect.getsourcefile(original),'exec',flags=__future__.annotations.compiler_flag,dont_inherit=True),ns)
 c.compute_clause_attractor_poles=types.MethodType(ns[original.__name__],c);return h
clean0=ro.clean_up_stimulus_in_ca3_attractor;prep0=c._prepare_language_query;dist0=c._language_token_distribution;apical0=c._language_apical_context;dec0=c._decoder_query
events=[];scores=[];train_preps=[];writes=[];learns=[];active_train=False;active_eval=False
@functools.wraps(clean0)
def clean(q,*args,**kw):
 f=sys._getframe(1);loc=f.f_locals
 real=f.f_code.co_name=='compute_clause_attractor_poles'
 out=clean0(q,*args,**kw)
 if real and (active_train or active_eval):
  path='fallback'if 'c_ids'in loc else ('subclause'if 'sub_ids'in loc else 'primary')
  source_ids=list(loc[{'fallback':'c_ids','subclause':'sub_ids','primary':'content_ids'}[path]])
  input_ids=list(loc.get('u_ids'if path=='fallback'else'cl_ids',[]));sdr=kw.get('q_sdr2048')
  events.append({'kind':'cleanup','path':path,'source_ids':source_ids,'input_ids':input_ids,'q':vec(q),'SDR_sha':sha(sdr),'result':vec(out[0]),'top_index':int(ro.last_top_pole_idx),'resonances':[float(x[0])for x in out[1]]})
 return out
ro.clean_up_stimulus_in_ca3_attractor=clean
@functools.wraps(prep0)
def prep(prompt,q,*args,**kw):
 i=len(events);sh=len(shams);out=prep0(prompt,q,*args,**kw)
 if active_train or active_eval:
  z={'kind':'prepare','prompt':prompt,'raw':vec(q),'chosen':vec(out[0]),'poles':[vec(x)for x in out[1]],'selected_indices':list(c.last_selected_ca3_pole_indices),'resonances':list(c.last_selected_ca3_pole_resonances),'cleanup':events[i:],'sham':shams[sh:]}
  events.append({k:v for k,v in z.items()if k not in ('cleanup','sham')})
  if active_train:train_preps.append(z)
 return out
c._prepare_language_query=prep
@functools.wraps(apical0)
def apical(q):
 out=apical0(q)
 if active_eval and out is not None:events.append({'kind':'apical','q_sha':sha(q),'row':out.get('pole_idx'),'resonance':float(out.get('resonance',0)or 0),'status':out.get('trace_status'),'trace':list(out.get('trace',[]))})
 return out
c._language_apical_context=apical
@functools.wraps(dist0)
def dist(q,prefix,pos,*args,**kw):
 out=dist0(q,prefix,pos,*args,**kw)
 if active_eval:
  tok,logits,physical,_=out;assert tok==ids and logits.numel()==50257
  feat=l.decoder_input(l.last_features);scores.append({'pos':int(pos),'prefix':list(prefix),'query':vec(q),'presented':vec(physical.presented_input),'feature':vec(feat),'score_sha':sha(logits),'eventful':bool(l.last_spike_nonzero),'winner':int(tok[int(logits.argmax())])if l.last_spike_nonzero else None})
 return out
c._language_token_distribution=dist
orig_write=ReadoutBanks._imprint_ca3_pole
@functools.wraps(orig_write)
def imprint(r,q,stimulus_ids,response_content_ids,f_mod):
 n=int(r.w_ca3_attractors.shape[0]);sims=(r.w_ca3_attractors@q).detach().cpu().tolist()
 idx=orig_write(r,q,stimulus_ids,response_content_ids,f_mod)
 after=int(r.w_ca3_attractors.shape[0])
 if active_train:
  assert r is ro and after in (n,n+1)
  writes.append({'lesson':len(writes),'q':vec(q),'stimulus_ids':list(stimulus_ids),'response_ids':list(response_content_ids),'pre_cosines':sims,'row':int(idx),'n_before':n,'n_after':after,'pole_after':vec(r.w_ca3_attractors[idx]),'SDR_sha':sha(r.w_ca3_sdr[idx])})
 return idx
ReadoutBanks._imprint_ca3_pole=staticmethod(imprint)
trace0=ro.register_episode_trace;trace_rows=[]
@functools.wraps(trace0)
def trace(idx,tok):
 before=ro.episode_trace_status(idx);out=trace0(idx,tok)
 if active_train:trace_rows.append({'row':int(idx),'tokens':list(tok),'before':before,'after':ro.episode_trace_status(idx),'trace':list(ro.episode_trace(idx))})
 return out
ro.register_episode_trace=trace
def panel(label,mode,subset=cases):
 global active_eval
 ast_hash=arm(mode);pin=owner()
 with ExternalEvaluationBackupCache()as cache:
  for case in subset:
   events.clear();scores.clear();shams.clear();assert owner()==pin;active_eval=True
   try:r=free(c,case,ids,cache,recovery=1,release=True,max_tokens=3)
   finally:active_eval=False
   assert owner()==pin and len(scores)==len(r['full_rank'])
   assert all(x['eventful']==y['eventful']and x['feature']['sha']==y['feature_sha256']for x,y in zip(scores,r['full_rank']))
   emit({'stage':'free','label':label,'mode':mode,'case':case.key,'row':r,'events':list(events),'scores':list(scores),'sham':list(shams),'ast':ast_hash,'owner':pin})
 emit({'stage':'restore','label':label,'mode':mode,'exact':owner()==pin})
try:
 emit({'stage':'start','seed':SEED,'mode':a.mode,'runtime':runtime_source_sha256(),'checkout':subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),'torch':torch.__version__,'source_hash':source_hash,'owner':owner(),'cases':[dataclasses.asdict(x)|{'ids':c.encode_text(x.prompt)}for x in cases]})
 panel('pristine',a.mode)
 arm(a.mode)
 for wave in range(1,4):
  schedule=[next(x for x in cases if x.assignment==(j+wave+cycle)%4 and x.role==(cycle+wave)%2)for cycle in range(6)for j in range(4)]
  assert len(schedule)==24 and all(s.split=='train'for s in schedule)
  before=owner();events.clear();shams.clear();train_preps.clear();writes.clear();trace_rows.clear();learns.clear();active_train=True
  pairs=[TokenizedDialogPair('ask_to_test_fallback_source',c.encode_text(z.prompt),[z.target],1.,split='train')for z in schedule]
  old=l.learn;c.life.cfg.language_full_window=True
  @functools.wraps(old)
  def learn(out,target,*args,**kw):
   ans=old(out,target,*args,**kw);learns.append({'target':int(target),'updated':bool(ans.get('updated')),'frames':[int(f.tick_id)for f in out.zone_event_frames]});return ans
  l.learn=learn
  try:r=c.train_wave_with_neuromodulator_reward(pairs,wave_idx=wave,training_modules=('spiking','dendritic','hippocampus'),query_preparation_mode='native',mesh_recovery_extra_windows=0)
  finally:active_train=False;delattr(l,'learn');c.life.cfg.language_full_window=False
  after=owner();assert len(train_preps)==len(writes)==24
  for i,(z,w,t) in enumerate(zip(schedule,writes,train_preps)):
   assert w['response_ids']==[z.target] and t['prompt']==z.prompt and w['lesson']==i
  emit({'stage':'train','wave':wave,'mode':a.mode,'schedule':[z.key for z in schedule],'before':before,'after':after,'ticks':after['clock']-before['clock'],'updates':r.get('spiking_token_updates'),'learns':learns,'preps':train_preps,'writes':writes,'traces':trace_rows,'bank_rows':[{'row':i,'status':ro.episode_trace_status(i),'trace':list(ro.episode_trace(i))}for i in range(len(ro.w_ca3_attractors))]})
  check_vocab(c,ids)
 panel('post',a.mode)
 if a.mode=='full':panel('crossover_stock','stock')
 emit({'stage':'terminal','status':'complete','owner':owner()})
finally:
 ReadoutBanks._imprint_ca3_pole=staticmethod(orig_write)
 c.close()
