"""Blue03A prospective same-source conditional association under native continual training."""
import argparse,hashlib,json,random,resource,time,contextlib,os
import torch
from live_content_credit import LiveScope
from live_stop_replay import LiveScope as ReplayScope
from content_dose import ContentLedger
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
SEED=3281
NAMES=('Alice','Bob','Peter','Sarah')
NAME_IDS=(14862, 5811, 5613, 10490)
MODES=('off',)
ARMS=('phase_capped',)
COLORS=('violet', 'olive', 'peach', 'cream')
COLOR_IDS=(45725, 19450, 47565, 8566)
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
  ('unknown-person',b'Leo gave a note to Alice. Who gave the note?','giver',(('Leo','giver'),('Alice','receiver')),'witnessed'),
  ('ambiguous-giver',b'Alice or Bob gave a note to Peter. Who gave the note?','giver',(('Alice','giver'),('Bob','giver'),('Peter','receiver')),'ambiguous'),
  ('conflicting-giver',b'Alice gave a note to Bob. Actually Peter gave it. Who gave the note?','giver',(('Alice','giver'),('Peter','giver'),('Bob','receiver')),'conflict')):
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
 start=time.monotonic();req(available()>=3400000,'bounded current resource start')
 def guard():req(time.monotonic()-start<min(2860,int(os.environ.get("BLUE09_LIMIT_S","2880"))-10) and resource.getrusage(resource.RUSAGE_SELF).ru_maxrss<=2936012 and available()>=1572864,'bounded fresh owner')
 core=Flat(root=a.assets,workers=1,cpu_threads=1,seed=SEED,cortical_shape=(4,256),speech_representation='coincidence',collect_telemetry=False);writer=None
 try:
  ids=list(range(50257));core.spiking_language_loop.ensure_tokens(ids);nr.check_vocab(core,ids)
  if SEED==3013:
   import run_cohort_3013 as cohort
   ae,be,truth=cohort.all_sources();names=cohort.NAMES;name_ids=cohort.NAME_IDS;colors=cohort.COLORS;color_ids=cohort.COLOR_IDS
  else:
   ae,be,truth=all_sources();names=NAMES;name_ids=NAME_IDS;colors=COLORS;color_ids=COLOR_IDS
  events=ae+be;decl=rp.declaration(events);rows=[]
  for e in events:
   resp=truth.get(e.source_id);p=tuple(core.encode_text(e.prompt));out=tuple(core.encode_text(resp))if resp else()
   req(p and orig.ar.EOS not in p and (not resp or out==((color_ids[colors.index(resp)]if e.source_id.startswith('B-')else name_ids[names.index(resp)]),)),'fixed actual BPE')
   rows.append(dict(key=e.source_id,prompt=e.prompt,prompt_ids=p,response=resp,response_ids=out,split=e.split,word=resp,source_role=e.requested_role,template=e.template))
  req(len({r['prompt_ids']for r in rows})==51,'distinct actual BPE sources')
  mapping={r['key']:r for r in rows};pin=nr.digest(core)
  emit(dict(stage='start',mode=a.mode,credit_arms=ARMS,seed=SEED,shared_credit_source='85c3a62fb86fd8e985120e0de0a80045d339a35f',latest_shared_review='e6b2d20d6ff68846b574e15449f482e994f4e1d4',phase_candidate_source='fbec7b3ac05df0251311e45c0d14d34e2a2a40e9',source=orig.ar.RUNTIME,torch=torch.__version__,owner=pin,cases=rows,source_declaration=decl,transport_sha=sha(ct.__file__),typed_facet=True,independent=True,facet_source_sha=sha(sq.fs.__file__),facet_support_sha=sha(sq.sc.__file__)))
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
  emit(dict(stage='A_qualified',owner=nr.digest(core),clock=int(core.chemistry.tick),rows=len(writer.rows),W=WA_sha))
  train_A=[r for r in post.values() if r['split']=='train']
  req(len(train_A)==16 and all(r['exact'] for r in train_A),'qualified old training cases')
  source=[(r['key'],phase,x) for r in train_A for phase,x in actual_reads(r)]
  req(len(source)==32 and sum(p=='STOP'for _,p,_ in source)==16,'actual A training-only first and natural STOP')
  X=np.stack([x for _,_,x in source]);_,sv,V=np.linalg.svd(X,full_matrices=False)
  rank=int((sv>sv[0]*1e-6).sum());Q=torch.from_numpy(V[:rank,:].T.copy())
  old_X=torch.from_numpy(X.astype(np.float32));targets=torch.tensor([post[k]['expected'][0 if phase=='first'else 1]for k,phase,_ in source],dtype=torch.long)
  old_scores=(old_X@core.spiking_language_loop.w_projector).double();idx=torch.arange(len(targets))
  req(torch.equal(old_scores.argmax(1),targets),'static train exact actual decoded scores')
  floor=.5*(old_scores[idx,targets,None]-old_scores)
  req(bool((floor>=0).all()),'valid initial margin floor')
  emit(dict(stage='margin_floor',count=len(targets),full_vocabulary=old_scores.shape[1],sha=tensor_sha(floor),fraction=.5,heldout_fit=False,minimum_non_target=float(floor[torch.arange(old_scores.shape[1])[None,:]!=targets[:,None]].min())))
  del old_scores

  emit(dict(stage='protection_span',rank=rank,source=[(k,p)for k,p,_ in source],singular_values=sv.tolist(),basis_sha=tensor_sha(Q),fit_max_residual=float(np.linalg.norm(X-X@Q.numpy()@Q.numpy().T,axis=1).max()),heldout_fit=False))
  panel([r for r in B if r['split']=='heldout'],'B-before-B')
  # Exact acquired same-owner snapshot and immutable witnessed rows, not independent processes per arm.
  saved=core.export_runtime_state();saved_sha=nr.data_sha256(saved);initial_owner=nr.digest(core)
  rows_A=writer.rows;side_A=writer._digest_rows();epoch=writer.registry.epoch
  rows_records,rows_pin=sidecar_snapshot(writer)
  bank_A=sw.capture_bank(writer.ro).digest()
  tg=torch.get_rng_state().clone();pg=random.getstate();ng=np.random.get_state()
  def restore():
   req(query.lease is None and not writer.writer_active,'quiescent owner')
   core.load_runtime_state(saved,remove_missing_attributes=True)
   torch.set_rng_state(tg);random.setstate(pg);np.random.set_state(ng)
   writer.rows=rows_A
   writer._check(core)
   req(nr.digest(core)==initial_owner and nr.data_sha256(saved)==saved_sha and writer._digest_rows()==side_A and sw.capture_bank(writer.ro).digest()==bank_A and writer.registry.epoch==epoch and sidecar_snapshot(writer)==(rows_records,rows_pin),'exact acquired state/W/bank/sidecar restoration')
  emit(dict(stage='same_owner_anchor',owner=initial_owner,W=WA_sha,snapshot=saved_sha,bank=bank_A,sidecar=side_A,epoch=epoch,sidecar_records=rows_records,sidecar_sha=rows_pin))
  frozen=json.loads((Path(__file__).resolve().parent.parent/'blue08_content_stop'/'reference_3281.json').read_text());ref=frozen['reference'];ap=frozen['anchors']
  req(anchor==ap['initial'] and WA_sha==ap['W'] and bank_A==ap['bank'] and side_A==ap['sidecar'] and epoch==ap['epoch'] and rows_pin==ap['sidecar_sha'],'historical reference anchor exact reacquisition')
  emit(dict(stage='frozen_reference',raw_sha=frozen['source_raw_sha'],anchor=ap,reference_sha=sha(Path(__file__).resolve().parent.parent/'blue08_content_stop'/'reference_3281.json')))
  outcomes={}
  for arm in ARMS:
   guard();restore();emit(dict(stage='arm_start',arm=arm,owner=nr.digest(core),clock=int(core.chemistry.tick),sidecar=writer._digest_rows()))
   ledger=ContentLedger(ref,arm!='phase_capped')
   def log(r):
    emit(dict(r,credit_arm=arm))
   query.emit=log
   try:
    for wave in range(4,7):
     guard();schedule=[mapping[e.source_id]for e in rp.schedule(be,wave-3)]
     req(len(schedule)==32 and all(r['split']=='train'and r['key'].startswith('B-')for r in schedule),'B train schedule')
     log(dict(stage='wave_begin',wave=wave))
     scope=LiveScope(core.spiking_language_loop,Q,arm,log,X=old_X,targets=targets,floor=floor,budget=ledger)
     def observed(r):log(dict(r,pilot_mode=a.mode))
     with contextlib.ExitStack() as stack:
      stack.enter_context(writer.batch_scope(core,[x['key']for x in schedule],observed))
      stack.enter_context(query.scope(training=True))
      stack.enter_context(orig.a2917.observe_training(core,Flat,'primary3',schedule,wave,observed,nr,guard))
      t=orig.ar.train(core,Pair,schedule,wave,scope,observed,guard)
     req(t['physical_ticks']==320 and core.chemistry.tick==320*wave,'native continual training clock')
    if ledger is not None:log(dict(stage='dose_terminal',**ledger.summary()))
    # native full free panel exact. Scope applies no forced decode/binding.
    def final_panel(ls,tag):
     return orig.panel(core,Flat,ls,ids,nr,observe,GenerationCase,score_raw,tag,a.mode,query,log,guard,max_tokens=2)
    fa=final_panel(A,'final-A');fb=final_panel(B,'final-B');negative=final_panel([r for r in rows if r['split']=='negative'],'negative')
    def authority(r):return [e for e in r['scoped']if e['stage']=='scoped_selected_row' and e['authority']]
    req(all(not authority(r) and not any(e['stage']=='context_transport' and e['applied']for e in r['scoped'])for r in negative.values()),'false source/transport authority')
    for k,r in (fa|fb).items():
     e=writer.events[k];rec=writer.receipts[(k,e.selected())];eligible=writer.scope.eligible_rows(writer.ro,writer.rows,rec)
     log(dict(stage='authority_check',key=k,eligible=list(eligible),selected=[x['row']for x in authority(r)],apical=[dict(row=x['row'],trace_status=x['trace_status'])for x in r['scoped']if x['stage']=='scoped_apical']))
    post_pin=nr.digest(core);W=core.spiking_language_loop.w_projector;moving=0.;protected=0.
    for j in range(0,W.size(1),2048):
     d=W[:,j:j+2048].double()-WA[:,j:j+2048].double()
     moving+=float(d.square().sum());protected+=float((Q.T@d).square().sum())
    log(dict(stage='actual_terminal_W_delta',delta_norm=moving**.5,protected_span_score_change_norm=protected**.5,W_A=WA_sha,W_B=nr.data_sha256(W),rank=rank))
    # Separate correct-prefix STOP on old held only, using native API's own policy.
    for x in A:
     if x['split']!='heldout':continue
     guard();before=nr.digest(core);side=writer._digest_rows();scoped=[]
     query.emit=scoped.append
     try:
      with orig.mode_scope(core,Flat,a.mode,query,[]) as clone:
       z=core.teacher_forced_likelihood(x['prompt'],x['response'],native_trace_diagnostics=True)
      req(z['available'] and z['token_count']==1 and z['termination']['available'] and z['termination']['position']==1,'native teacher prefix STOP inventory')
      log(dict(stage='teacher_prefix',key=x['key'],split=x['split'],reference=x['response'],actual=z,scoped=scoped,owner_after=before))
     except Exception as e:
      log(dict(stage='teacher_prefix_failure',key=x['key'],error_type=type(e).__name__,error=str(e)));raise
     finally:
      query.emit=log
      req(nr.digest(core)==before and writer._digest_rows()==side and query.lease is None,'exact teacher diagnostic rollback')
    req(nr.digest(core)==post_pin,'final owner exact restore')
    outcomes[arm]=dict(A_exact=sum(r['exact']for r in fa.values()),B_exact=sum(r['exact']for r in fb.values()),A_held=sum(r['exact']for r in fa.values()if r['split']=='heldout'),B_held=sum(r['exact']for r in fb.values()if r['split']=='heldout'),joint=all(r['exact']for r in list(fa.values())+list(fb.values())),final_owner=nr.digest(core),clock=int(core.chemistry.tick))
    log(dict(stage='arm_terminal',status='COMPLETE',**outcomes[arm]))
    req(outcomes[arm]['A_exact']==24 and outcomes[arm]['B_exact']==18 and nr.data_sha256(W)=='416e809801c17a7fe13485ab41059d7babfef5f5559b153468a41432c04907df','exact post-B W and behavior replay')
    refs=[(r['key'],x)for r in (list(fa.values())+list(fb.values()))if r['split']=='train'for ph,x in actual_reads(r)if ph=='first']
    req(len(refs)==32,'actual train onset observations')
    M=np.stack([x for k,x in refs]);_,ss,VV=np.linalg.svd(M,full_matrices=False);rrank=int((ss>ss[0]*1e-6).sum());Qstop=torch.from_numpy(VV[:rrank,:].T.copy())
    snapB=core.export_runtime_state();snapBsha=nr.data_sha256(snapB);ownerB=nr.digest(core);rowsB=writer.rows;sideB=writer._digest_rows();epochB=writer.registry.epoch;sourceB=sidecar_snapshot(writer);bankB=sw.capture_bank(writer.ro).digest()
    tb=torch.get_rng_state().clone();pb=random.getstate();nb=np.random.get_state()
    def restoreB():
     req(query.lease is None and not writer.writer_active,'B quiescent owner')
     core.load_runtime_state(snapB,remove_missing_attributes=True);torch.set_rng_state(tb);random.setstate(pb);np.random.set_state(nb);writer.rows=rowsB;writer._check(core)
     req(nr.digest(core)==ownerB and nr.data_sha256(snapB)==snapBsha and writer._digest_rows()==sideB and writer.registry.epoch==epochB and sidecar_snapshot(writer)==sourceB and sw.capture_bank(writer.ro).digest()==bankB,'exact acquired B snapshot restore')
    emit(dict(stage='replay_anchor',owner=ownerB,W=nr.data_sha256(W),bank=bankB,sidecar=sideB,epoch=epochB,Q=tensor_sha(Qstop),rank=rrank,source=[k for k,x in refs],clock=int(core.chemistry.tick)))
    for rep in ('replay_none','replay_sham','replay_null'):
     restoreB();emit(dict(stage='replay_start',arm=rep,owner=nr.digest(core),clock=int(core.chemistry.tick)))
     def rlog(z):emit(dict(z,replay_arm=rep))
     query.emit=rlog
     try:
      schedule=[mapping[e.source_id]for e in rp.schedule(be,1)]
      req(len(schedule)==32 and all(r['split']=='train' for r in schedule),'train-only replay')
      scope=ReplayScope(core.spiking_language_loop,Qstop,rep,rlog,X=old_X,targets=targets,floor=floor)
      def robs(z):rlog(dict(z,pilot_mode=a.mode))
      with contextlib.ExitStack() as stack:
       stack.enter_context(writer.batch_scope(core,[x['key']for x in schedule],robs));stack.enter_context(query.scope(training=True));stack.enter_context(orig.a2917.observe_training(core,Flat,'primary3',schedule,7,robs,nr,guard))
       t=orig.ar.train(core,Pair,schedule,7,scope,robs,guard)
      req(t['physical_ticks']==320 and core.chemistry.tick==2240,'exact extra replay clock')
      oa=orig.panel(core,Flat,A,ids,nr,observe,GenerationCase,score_raw,'final-A',a.mode,query,rlog,guard,max_tokens=2)
      ob=orig.panel(core,Flat,B,ids,nr,observe,GenerationCase,score_raw,'final-B',a.mode,query,rlog,guard,max_tokens=2)
      neg=orig.panel(core,Flat,[r for r in rows if r['split']=='negative'],ids,nr,observe,GenerationCase,score_raw,'negative',a.mode,query,rlog,guard,max_tokens=2)
      req(all(not authority(r) and not any(e['stage']=='context_transport' and e['applied']for e in r['scoped'])for r in neg.values()),'no false negative authority')
      rlog(dict(stage='replay_terminal',status='COMPLETE',A_exact=sum(z['exact'] for z in oa.values()),B_exact=sum(z['exact'] for z in ob.values()),A_held=sum(z['exact'] for z in oa.values()if z['split']=='heldout'),B_held=sum(z['exact'] for z in ob.values()if z['split']=='heldout'),owner=nr.digest(core),clock=int(core.chemistry.tick)))
     finally:
      query.emit=emit;restoreB();emit(dict(stage='replay_restored',arm=rep,owner=nr.digest(core),clock=int(core.chemistry.tick)))

   finally:
    query.emit=emit;restore();emit(dict(stage='arm_restored',arm=arm,owner=nr.digest(core),bank=sw.capture_bank(writer.ro).digest(),sidecar=writer._digest_rows(),clock=int(core.chemistry.tick)))
  emit(dict(stage='terminal',status='COMPLETE',seed=SEED,clock=int(core.chemistry.tick),outcomes=outcomes,exact_same_owner=True,final_owner=nr.digest(core),release_permitted=False,rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,wall_s=time.monotonic()-start))

 finally:
  if writer is not None:writer.close()
  core.close()
def main():
 p=argparse.ArgumentParser();p.add_argument('--repo',type=Path,required=True);p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--mode',choices=MODES,default='off');p.add_argument('--seed',type=int,choices=(3281,),required=True);a=p.parse_args()
 global SEED;SEED=a.seed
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
