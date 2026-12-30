"""Prospective G8 protected literal source acquisition, experimental only.
Requires exact native source, public GPT-2 assets and disposable owner.
No default change, no heldout fitting, no active source address intervention.
"""
import argparse,contextlib,functools,hashlib,json,random,resource,time
from pathlib import Path
import numpy as np
import run_native as rn
import crossed_panel as cross
import typed_filter as tf
import typed_geometry as tg
import typed_credit_basis as tb
SEEDS=(4001,4003,4007);ARMS=('stock','preserve','sham');EOS=50256
LABELS=('amber','silver','gold','green','yellow','orange','purple','white')
PIN={rn:'ab09828fdde658a031354511bfb8412e8536752d74ac384cc00cf6d7e04fd384',rn.ar:'41c153964f1025b85fb661b6aa7a5269b21b9b73dca6ce9f7592c9e451d09ca8',rn.cap:'c3c58daa8072b09de0bd7da19b6af00e2e888caf2a8c876b1e8cafc8ac4f5457',rn.a2917:'11904658a9b5e9f6a2d7a4be58715ea1b33e4cba5a23658514146f09d408d577',tf:'92758358efc79c60513edddd4d5603d56f4e9cf3bfbf456b64041a5bc7faeb2c',cross:'32a924a4b89b642a9afd9df1fbfb883c1d22d0143467d945a7a82e1946423e9f',tg:'ca2a99f66847c1429af6506b7c6c28c50e24b8e0f727b00e4cf5134997548e3c',tb:'6f9d2b6fa645192a23993aa0e3417b22405f4713284fd9ee22aea5377ef92bb2'}
def req(x,msg):
 if not x:raise RuntimeError(msg)
def sha(b):return hashlib.sha256(b).hexdigest()
def inventory():
 rows=[]
 for i in range(4):
  kind='ref' if i<2 else 'mass'
  for split,template in [('train',0),('heldout',1)]:
   src=cross.source(i,(i%2,template,i%2,i//2,0,0,0),'B');raw=src.raw;f=cross.parse(raw)
   span=f.participants[i%2].identity if kind=='ref' else f.participants[i%2].measurement
   replacement=f'R{80+i:02d}'.encode() if kind=='ref' else str(12+i).encode()
   changed=raw[:span.start]+replacement+raw[span.end:]
   req(cross.parse(changed) is not None and changed[:span.start]+raw[span.start:span.end]+changed[span.start+len(replacement):]==raw,'exact one literal edit')
   for side,b in enumerate((raw,changed)):
    label=LABELS[i*2+side];req(label.encode()not in b,'hidden badge absent raw')
    rows.append(dict(key=f'B-{kind}-{i}-{side}-{split}',pair=f'B-{kind}-{i}',phase='B',kind=kind,side=side,split=split,prompt=b.decode(),response=label,content_words=1,template=template,raw_sha=sha(b),changed_literal_span=[span.start,span.end]))
 req(len(rows)==len({r['prompt']for r in rows})==16,'unique source inventory')
 for i in range(4):
  for side in range(2):
   a,b=[r for r in rows if r['pair'].endswith(str(i))and r['side']==side]
   req(a['response']==b['response'] and cross.relation_key(a['prompt'].encode())==cross.relation_key(b['prompt'].encode()),'held is known fact/new wrapper')
 return rows

def schedule(rows,wave):
 train=[r for r in rows if r['split']=='train'];d={(int(r['pair'].split('-')[-1]),r['side']):r for r in train}
 out=[d[((i+wave)%4,(j+wave+i)%2)]for j in range(2)for i in range(4)]
 req(len(out)==8 and len({r['key']for r in out})==8,'balanced source schedule');return out

@contextlib.contextmanager
def filter_training(core,rows,mode,wave,emit):
 # Scope each real preparation, no target IDs passed into FilterScope.
 old=core._prepare_language_query;n=0
 @functools.wraps(old)
 def f(prompt,q,*a,**kw):
  nonlocal n
  req(n<len(rows)and prompt==rows[n]['prompt'],'exact native training source schedule')
  row=rows[n];n+=1;rows_seen=[]
  def local(x):rows_seen.append(x);emit(dict(x,wave=wave,key=row['key'],arm=mode,split='train'))
  # Temporarily unwrap only current owner seam: nested scope captures original
  # bound method, not itself. Outer hooks are restored exactly.
  with rn.ar.hook(core,'_prepare_language_query',old):
   with tf.FilterScope(core,prompt.encode(),cross.parse,mode,local).scope():
    result=core._prepare_language_query(prompt,q,*a,**kw)
  req(sum(e['stage']=='source_begin'for e in rows_seen)==1 and any(e['stage']=='typed_filter'for e in rows_seen),'complete actual source filter receipt')
  return result
 with rn.ar.hook(core,'_prepare_language_query',f):yield
 req(n==len(rows),'all real training sources observed')

def panel(core,rows,ids,nr,observe,GenerationCase,score_raw,tag,mode,emit,guard):
 pin=nr.digest(core);w=nr.data_sha256(core.spiking_language_loop.w_projector);results={}
 with nr.ExternalEvaluationBackupCache()as cache:
  for x in rows:
   guard();before=int(core.chemistry.tick);want=list(x['response_ids'])+[EOS];ref=GenerationCase(x['key'],x['key'],x['prompt'],(x['response'],));ge=[]
   # A never receives the B adapter. Score references enter only native observer/evaluator.
   scope=contextlib.nullcontext()if x['key'].startswith('A-') or mode=='bare' else tf.FilterScope(core,x['prompt'].encode(),cross.parse,mode,ge.append).scope()
   with core.evaluation_context(external_backup_cache=cache):
    with scope,rn.cap.observe_source(core,'stock')as events,observe(core,want,ids,1)as(ranks,receipts):
     gen=core.pure_neural_generate_response(x['prompt'],max_tokens=2,use_ngrams=False,beam_width=1,branch_factor=1,mesh_recovery_extra_windows=1,release_adaptation=True,query_preparation_mode='native',enable_multi_hop=False)
    end=int(core.chemistry.tick);check=nr.verify_recovered_rollout(core,ref,gen,receipts,start_tick=before,end_tick=end,max_tokens=2,recovery=1,release=True);raw=score_raw(ref,gen,eos_token_id=EOS,physical_ticks=end-before,max_tokens=2,expected_vocab_count=50257);raw.update(check)
   req(nr.digest(core)==pin and nr.data_sha256(core.spiking_language_loop.w_projector)==w and core.chemistry.tick==before,'exact evaluation rollback')
   phys=[e for e in events if e['stage']=='physical'];req([e['tick']for e in phys]==list(range(before+1,end+1)),'complete actual ticks')
   exact=raw['decision_ids']==want and raw['learned_eos'] and raw['eventless_decisions']==0 and raw['observed_output'].strip()==x['response']
   entry=dict(stage='panel',tag=tag,arm=mode,key=x['key'],split=x['split'],pair=x.get('pair'),expected=want,exact=exact,actual=raw,ranks=ranks,receipts=receipts,events=events,geometry=ge,owner_after=pin,W_after=w)
   emit(entry);results[x['key']]=entry
 return results

def summary(A,B,rr):
 held=[r for r in B if r['split']=='heldout'];train=[r for r in B if r['split']=='train']
 return dict(A_exact=sum(rr[r['key']]['exact']for r in A),Btrain_exact=sum(rr[r['key']]['exact']for r in train),Bheld_exact=sum(rr[r['key']]['exact']for r in held),held_pairs_exact=sum(all(rr[r['key']]['exact']for r in held if r['pair']==p)for p in sorted({r['pair']for r in held})),B_eventful=sum(bool(rr[r['key']]['ranks'])and rr[r['key']]['ranks'][0]['eventful']for r in B))

def run(a,emit):
 req(a.seed in SEEDS and all(sha(Path(mod.__file__).read_bytes())==v for mod,v in PIN.items()),'frozen source pins / prospective seed')
 torch,Flat,Pair,GenerationCase,score_raw,nr,observe=rn.ar.source(a.repo.resolve(),a.assets.resolve())
 torch.set_num_threads(1);torch.set_num_interop_threads(1);random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed);start=time.monotonic()
 req(rn.ar.available()>=5033165,'bounded start')
 def guard():req(time.monotonic()-start<3600 and resource.getrusage(resource.RUSAGE_SELF).ru_maxrss<=2936012 and rn.ar.available()>=1572864,'bounded disposable native scope')
 core=Flat(root=a.assets.resolve(),workers=1,cpu_threads=1,seed=a.seed,cortical_shape=(4,256),speech_representation='coincidence',collect_telemetry=False)
 try:
  ids=list(range(50257));core.spiking_language_loop.ensure_tokens(ids);nr.check_vocab(core,ids)
  rawA=rn.ar.design()[0];A=rn.ar.freeze(core,rawA);B=rn.ar.freeze(core,inventory());lex=[x for x in A if x['variant']in(0,2)]
  req(len(lex)==8 and len(B)==16 and len({tuple(x['prompt_ids'])for x in A+B})==len(A+B),'prewarm all exact source ids')
  req({tuple(x['response_ids'])for x in B}=={(i,)for i in (36505,8465,3869,4077,7872,10912,14032,2330)},'frozen full BPE badge inventory')
  emit(dict(stage='start',seed=a.seed,runtime=rn.ar.RUNTIME,cases=A+B,pins={m.__name__:v for m,v in PIN.items()},owner=nr.digest(core),arms=ARMS))
  def read(rows,tag,mode):return panel(core,rows,ids,nr,observe,GenerationCase,score_raw,tag,mode,emit,guard)
  fresh=read(lex,'fresh-A','bare')
  for wave in (1,2,3):
   rr=rn.ar.lexical_schedule(A,wave);scope=rn.ar.PositionScope(core.spiking_language_loop,'stock_observe')
   with rn.a2917.observe_training(core,Flat,'stock',rr,wave,emit,nr,guard):t=rn.ar.train(core,Pair,rr,wave,scope,emit,guard)
   req(t['physical_ticks']==240,'fixed stock A wave')
  acquired=read(lex,'acquired-A','bare');hh=[x['key']for x in lex if x['split']=='heldout']
  if not(all(x['exact']for x in acquired.values())and all(not fresh[k]['exact']and fresh[k]['ranks']and fresh[k]['ranks'][0]['eventful']for k in hh)):
   emit(dict(stage='terminal',status='A_GATE_NOT_ACCEPTED',A_exact=sum(x['exact']for x in acquired.values()),B_started=False,release_permitted=False));return
  pre=nr.digest(core);W=nr.data_sha256(core.spiking_language_loop.w_projector);snap=core.export_runtime_state();sp=nr.data_sha256(snap);tick=int(core.chemistry.tick);tr=torch.get_rng_state().clone();py=random.getstate();np_rng=np.random.get_state()
  def restore():
   core.load_runtime_state(snap,remove_missing_attributes=True);torch.set_rng_state(tr);random.setstate(py);np.random.set_state(np_rng)
   req(nr.digest(core)==pre and nr.data_sha256(snap)==sp and nr.data_sha256(core.spiking_language_loop.w_projector)==W and core.chemistry.tick==tick,'exact acquired owner restoration')
  bare=read(B[:2],'stock-bare-preflight','bare');wrapped=read(B[:2],'stock-wrapped-preflight','stock')
  for k in bare:
   for fld in ('actual','ranks','receipts'):
    req(bare[k][fld]==wrapped[k][fld],'actual stock wrapped/bare parity '+fld)
   req([x for x in bare[k]['events']if x['stage']=='physical']==[x for x in wrapped[k]['events']if x['stage']=='physical'],'physical stock wrapped/bare parity')
  emit(dict(stage='stock_parity',status='PASS',cases=2))
  for mode in ARMS:
   guard();restore();before=read(lex+B,'pre-B',mode)
   req(all(before[x['key']]['exact']for x in lex),'A old read gate before B')
   doses=[]
   try:
    for wave in (4,5,6,7):
     rr=schedule(B,wave);scope=rn.ar.PositionScope(core.spiking_language_loop,'stock_observe')
     def log(r):emit(dict(r,arm=mode))
     with filter_training(core,rr,mode,wave,emit),rn.a2917.observe_training(core,Flat,'stock',rr,wave,log,nr,guard):t=rn.ar.train(core,Pair,rr,wave,scope,log,guard)
     req(t['physical_ticks']==80,'fixed B wave')
     doses.append(dict(physical_ticks=t['physical_ticks'],scored=t['scored'],eventless=t['eventless'],actual_mesh_vector_encoder_applied_norm_sum=sum(float(x['actual_applied_norm'])for x in scope.rows),actual_W_applied_norm_sum=sum(float(x['w_applied'])for x in scope.rows),actual_temporal_applied_norm_sum=sum(float(x['temporal_applied'])for x in scope.rows),actual_mesh_applied_norm_sum=sum(float(x['mesh_applied'])for x in scope.rows)))
    post=read(lex+B,'post-B',mode)
    before_correct={x['key']for x in B if before[x['key']]['exact']};newly=sum(bool(post[x['key']]['exact']and x['key']not in before_correct and before[x['key']]['ranks']and before[x['key']]['ranks'][0]['eventful'])for x in B if x['split']=='heldout')
    emit(dict(stage='arm_terminal',arm=mode,status='COMPLETE',pre=summary(lex,B,before),post=summary(lex,B,post),newly_correct_eventful_held=newly,doses=doses,owner=nr.digest(core)))
   finally:restore()
  emit(dict(stage='terminal',status='COMPLETE',same_acquired_owner=nr.digest(core)==pre,wall_s=time.monotonic()-start,peak_rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,release_permitted=False))
 finally:core.close()
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--repo',type=Path,required=True);p.add_argument('--assets',type=Path,required=True);p.add_argument('--seed',type=int,choices=SEEDS,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();written=0
 with a.out.open('x')as f:
  def emit(r):
   global written
   s=json.dumps(r,allow_nan=False,sort_keys=True,separators=(',',':'))+'\n';written+=len(s.encode());req(written<=512*1024**2,'bounded log');f.write(s);f.flush()
  try:run(a,emit)
  except BaseException as e:emit(dict(stage='terminal',status='FAIL',error_type=type(e).__name__,error=str(e),release_permitted=False));raise
