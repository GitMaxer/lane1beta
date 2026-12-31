"""Blue03A prospective same-source conditional association under native continual training."""
import argparse,hashlib,json,random,resource,time,contextlib
import torch
from live_credit import LiveScope
from protection_geometry import rows as actual_reads
from credit import sha as tensor_sha
from pathlib import Path
import numpy as np
import role_native_pilot as orig
import stable_preflight as prior
import role_source_panel as rp
import facet_controller as sq
import facet_writer as sw
import facet_transport as ct
from acquired_position_runner import available
SEED=3089
NAMES=('Anna','Kate','Paul','Hugo')
NAME_IDS=(11735,16693,3362,25930)
MODES=('off',)
ARMS=('stock','protected','norm_sham')
COLORS=('black','white','gold','brown')
COLOR_IDS=(2042,2330,3869,7586)
def req(v,m):
 if not v:raise RuntimeError(m)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def sidecar_snapshot(writer):
 # Ordered complete literal receipt identity, current authority and exact query bytes.
 records=[]
 for r in writer.rows:
  x=r.receipt;q=r.query
  records.append(dict(scope=x.scope,source_id=x.source_id,revision=x.revision,occurrence_id=x.occurrence_id,raw_sha=x.raw_sha,start=x.start,end=x.end,role=x.role,source_class=x.source_class,identity=x.identity,current=writer.registry.current(x),q_dtype=str(q.dtype),q_shape=list(q.shape),q_sha=hashlib.sha256(q.tobytes()).hexdigest(),q_bytes=q.tobytes().hex()))
 return records,hashlib.sha256(json.dumps(records,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def panel_source():
 events=[];truth={}
 for split,pairs,templates in [('train',((0,1),(2,3)),(0,1)),('heldout',((0,2),(1,3)),(2,))]:
  for i,pair in enumerate(pairs):
   for j in (0,1):
    g,r=(NAMES[n]for n in (pair if j==0 else pair[::-1]))
    for k,role in enumerate(rp.ROLES):
     for t in templates:
      key=f'{split}-{i}-{j}-{role}-{t}'
      events.append(rp.source_event(key,split,t,g,r,role))
      truth[key]=NAMES[pair[j^k]]
 for key,sentence,role,names,status in (
  ('unknown-person',b'Leo gave a note to Anna. Who gave the note?','giver',(('Leo','giver'),('Anna','receiver')),'witnessed'),
  ('ambiguous-giver',b'Anna or Kate gave a note to Paul. Who gave the note?','giver',(('Anna','giver'),('Kate','giver'),('Paul','receiver')),'ambiguous'),
  ('conflicting-giver',b'Anna gave a note to Kate. Actually Paul gave it. Who gave the note?','giver',(('Anna','giver'),('Paul','giver'),('Kate','receiver')),'conflict')):
  events.append(rp.SourceEvent(key,0,sentence,'negative',0,role,tuple(rp.span(sentence,name,r)for name,r in names),status))
 req(len(events)==len({e.raw for e in events})==27,'fixed case inventory')
 return tuple(events),truth
def all_sources():
 a,truth=panel_source();b=[]
 for e in a:
  if e.split=='negative':continue
  # The literal relationship observations are identical, the question asks a
  # new learned attribute. No color appears in any source bytes.
  sentence=e.prompt.split('. ',1)[0]+'.'
  if e.template==0:q=' What badge color did the '+e.requested_role+' wear?'
  elif e.template==1:q=' State the '+('sender'if e.requested_role=='giver'else'recipient')+' badge color.'
  else:q=' Identify the badge color of the '+e.requested_role+'.'
  raw=(sentence+q).encode();k='B-'+e.source_id
  b.append(rp.SourceEvent(k,0,raw,e.split,e.template,e.requested_role,tuple(rp.span(raw,o.literal,o.role)for o in e.occurrences)))
  truth[k]=COLORS[NAMES.index(truth[e.source_id])]
 req(len(a)==27 and len(b)==24 and len({e.raw for e in a+tuple(b)})==51,'distinct A/B source inventory')
 return a,tuple(b),truth
def run(a,emit):
 req(all(sha(m.__file__)==h for m,h in(prior.PINS|orig.PINS).items()),'exact imported helper source guard')
 torch,Flat,Pair,GenerationCase,score_raw,nr,observe=orig.ar.source(a.repo,a.assets)
 torch.set_num_threads(1);torch.set_num_interop_threads(1);random.seed(SEED);np.random.seed(SEED);torch.manual_seed(SEED)
 start=time.monotonic();req(available()>=4194304,'resource start')
 def guard():req(time.monotonic()-start<1800 and resource.getrusage(resource.RUSAGE_SELF).ru_maxrss<=1887436 and available()>=1572864,'bounded fresh owner')
 core=Flat(root=a.assets,workers=1,cpu_threads=1,seed=SEED,cortical_shape=(4,256),speech_representation='coincidence',collect_telemetry=False);writer=None
 try:
  ids=list(range(50257));core.spiking_language_loop.ensure_tokens(ids);nr.check_vocab(core,ids)
  ae,be,truth=all_sources();events=ae+be;decl=rp.declaration(events);rows=[]
  for e in events:
   resp=truth.get(e.source_id);p=tuple(core.encode_text(e.prompt));out=tuple(core.encode_text(resp))if resp else()
   req(p and orig.ar.EOS not in p and (not resp or out==((COLOR_IDS[COLORS.index(resp)]if e.source_id.startswith('B-')else NAME_IDS[NAMES.index(resp)]),)),'fixed actual BPE')
   rows.append(dict(key=e.source_id,prompt=e.prompt,prompt_ids=p,response=resp,response_ids=out,split=e.split,word=resp,source_role=e.requested_role,template=e.template))
  req(len({r['prompt_ids']for r in rows})==51,'distinct actual BPE sources')
  mapping={r['key']:r for r in rows};pin=nr.digest(core)
  emit(dict(stage='start',mode=a.mode,credit_arm=a.arm,seed=SEED,source=orig.ar.RUNTIME,torch=torch.__version__,owner=pin,cases=rows,source_declaration=decl,transport_sha=sha(ct.__file__),typed_facet=True,independent=True,facet_source_sha=sha(sq.fs.__file__),facet_support_sha=sha(sq.sc.__file__)))
  writer=sw.ScopedWriter(core,events);controller=sq.QueryController(core,writer,'stable_role',emit);query=ct.ContextTransport(controller,a.mode,emit)
  def panel(ls,tag,mode=a.mode,controller=query,max_tokens=2):
   return orig.panel(core,Flat,ls,ids,nr,observe,GenerationCase,score_raw,tag,mode,controller,emit,guard,max_tokens=max_tokens)
  initial=panel([r for r in rows if not r['key'].startswith('B-') and (r['split']=='heldout' or r['split']=='train' and r['template']==0)],'stock-initial','stock',None)
  anchor,body=orig.anchor(core,rows,decl,initial,nr,SEED)
  emit(dict(stage='initial_anchor',sha256=anchor,body=body))
  req(nr.digest(core)==pin and not writer.rows and core.chemistry.tick==0,'pristine owner rollback')
  for wave in range(1,4):
   guard();schedule=[mapping[e.source_id]for e in rp.schedule(ae,wave)]
   req(len(schedule)==32 and all(r['split']=='train' for r in schedule),'train schedule')
   emit(dict(stage='wave_begin',wave=wave))
   orig.train_wave(core,Flat,schedule,Pair,wave,a.mode,writer,query,emit,nr,guard)
   req(core.chemistry.tick==320*wave,'native training clock')
  A=[r for r in rows if r['split']!='negative' and not r['key'].startswith('B-')]
  B=[r for r in rows if r['key'].startswith('B-')]
  post=panel(A,'post-A')
  if not all(r['exact'] for r in post.values()):
   emit(dict(stage='terminal',status='A_NOT_QUALIFIED',mode=a.mode,exacts=sum(r['exact']for r in post.values()),clock=int(core.chemistry.tick),B_started=False,release_permitted=False));return
  WA=core.spiking_language_loop.w_projector.detach().clone();WA_sha=nr.data_sha256(WA)
  sidecar_records,sidecar_sha=sidecar_snapshot(writer)
  emit(dict(stage='A_qualified',owner=nr.digest(core),clock=int(core.chemistry.tick),rows=len(writer.rows),sidecar_sha=sidecar_sha,sidecar_records=sidecar_records,W=WA_sha))
  train_A=[r for r in post.values() if r['split']=='train']
  req(len(train_A)==16 and all(r['exact'] for r in train_A),'qualified old training cases')
  source=[(r['key'],phase,x) for r in train_A for phase,x in actual_reads(r)]
  req(len(source)==32 and sum(p=='STOP'for _,p,_ in source)==16,'actual A training-only first and natural STOP')
  X=np.stack([x for _,_,x in source]);_,sv,V=np.linalg.svd(X,full_matrices=False)
  rank=int((sv>sv[0]*1e-6).sum());Q=torch.from_numpy(V[:rank,:].T.copy())
  emit(dict(stage='protection_span',rank=rank,source=[(k,p)for k,p,_ in source],singular_values=sv.tolist(),basis_sha=tensor_sha(Q),fit_max_residual=float(np.linalg.norm(X-X@Q.numpy()@Q.numpy().T,axis=1).max()),heldout_fit=False))
  panel([r for r in B if r['split']=='heldout'],'B-before-B')
  for wave in range(4,7):
   guard();schedule=[mapping[e.source_id]for e in rp.schedule(be,wave-3)]
   req(len(schedule)==32 and all(r['split']=='train'and r['key'].startswith('B-')for r in schedule),'B train schedule')
   emit(dict(stage='wave_begin',wave=wave))
   scope=LiveScope(core.spiking_language_loop,Q,a.arm,emit)
   def observed(r):emit(dict(r,pilot_mode=a.mode))
   with contextlib.ExitStack() as stack:
    stack.enter_context(writer.batch_scope(core,[x['key']for x in schedule],observed))
    stack.enter_context(query.scope(training=True))
    stack.enter_context(orig.a2917.observe_training(core,Flat,'primary3',schedule,wave,observed,nr,guard))
    t=orig.ar.train(core,Pair,schedule,wave,scope,observed,guard)
   req(t['physical_ticks']==320 and core.chemistry.tick==320*wave,'native continual training clock')
  fa=panel(A,'final-A');fb=panel(B,'final-B');negative=panel([r for r in rows if r['split']=='negative'],'negative')
  def authority(r):return [e for e in r['scoped']if e['stage']=='scoped_selected_row' and e['authority']]
  for k,r in (fa|fb).items():
   e=writer.events[k];rec=writer.receipts[(k,e.selected())];eligible=writer.scope.eligible_rows(writer.ro,writer.rows,rec)
   emit(dict(stage='authority_check',key=k,eligible=list(eligible),selected=[x['row']for x in authority(r)],apical=[dict(row=x['row'],trace_status=x['trace_status'])for x in r['scoped']if x['stage']=='scoped_apical']))
  req(all(not authority(r) and not any(e['stage']=='context_transport' and e['applied']for e in r['scoped'])for r in negative.values()),'false source/transport authority')
  # Exact actual rounded W change measured on the acquired old read span.
  post_pin=nr.digest(core);W=core.spiking_language_loop.w_projector
  moving=0.;protected=0.
  for j in range(0,W.size(1),2048):
   d=W[:,j:j+2048].double()-WA[:,j:j+2048].double()
   moving+=float(d.square().sum());protected+=float((Q.T@d).square().sum())
  emit(dict(stage='actual_terminal_W_delta',delta_norm=moving**.5,protected_span_score_change_norm=protected**.5,W_A=WA_sha,W_B=nr.data_sha256(W),rank=rank))
  # Independent native teacher-prefix read after full free A/B. It is not a
  # freely emitted EOS. Stock teacher-forced API uses its own zero-extra
  # recovery and prefill policy; report it as such.
  for x in A:
   guard();before=nr.digest(core);side=writer._digest_rows();scoped=[]
   query.emit=scoped.append
   try:
    with orig.mode_scope(core,Flat,a.mode,query,[]) as clone:
     z=core.teacher_forced_likelihood(x['prompt'],x['response'],native_trace_diagnostics=True)
    req(z['available'] and z['token_count']==1 and z['termination']['available'] and z['termination']['position']==1,'native teacher prefix STOP inventory')
    emit(dict(stage='teacher_prefix',key=x['key'],split=x['split'],reference=x['response'],expected=x['response_ids']+[50256] if type(x['response_ids'])is list else list(x['response_ids'])+[50256],actual=z,scoped=scoped,owner_after=before))
   except Exception as e:
    emit(dict(stage='teacher_prefix_failure',key=x['key'],error_type=type(e).__name__,error=str(e)))
    raise
   finally:
    query.emit=emit
    req(nr.digest(core)==before and writer._digest_rows()==side and query.lease is None,'exact teacher diagnostic rollback')
  req(nr.digest(core)==post_pin,'final owner exact restore')
  emit(dict(stage='terminal',status='COMPLETE',mode=a.mode,credit_arm=a.arm,seed=SEED,clock=int(core.chemistry.tick),source_rows=len(writer.rows),keys=len({r.receipt.key for r in writer.rows}),A_exact=sum(r['exact']for r in fa.values()),B_exact=sum(r['exact']for r in fb.values()),joint=all(r['exact']for r in list(fa.values())+list(fb.values())),final_owner=nr.digest(core),B_started=True,release_permitted=False,rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,wall_s=time.monotonic()-start))

 finally:
  if writer is not None:writer.close()
  core.close()
def main():
 p=argparse.ArgumentParser();p.add_argument('--repo',type=Path,required=True);p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--mode',choices=MODES,default='off');p.add_argument('--arm',choices=ARMS,required=True);a=p.parse_args()
 a.repo=a.repo.resolve();a.assets=a.assets.resolve();req(not a.out.exists(),'unique output')
 written=0
 with a.out.open('x')as f:
  def emit(r):
   nonlocal written
   l=json.dumps(r,allow_nan=False,sort_keys=True,separators=(',',':'),ensure_ascii=True)+'\n';written+=len(l);req(written<=650*1024**2,'evidence bound');f.write(l);f.flush()
  try:run(a,emit)
  except sw.AdmissionAbstention as e:emit(dict(stage='terminal',status='NOT_ACCEPTED',reason=str(e),discarded_disposable_owner=True,release_permitted=False))
  except BaseException as e:emit(dict(stage='terminal',status='FAIL',error_type=type(e).__name__,error=str(e),discarded_disposable_owner=True,release_permitted=False));raise
if __name__=='__main__':main()
