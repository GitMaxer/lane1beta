"""Independent prospective Wave5 equal-actual-dose phase/slack/sham experiment."""
import argparse,base64,hashlib,json,random,resource,time,contextlib,os,shutil
import torch
from live_v18_credit import LiveScope,raw_f32
from v18_adapter import V18Ledger, references,canonical_slot,sha_obj
from within_owner_fields_v2 import ObservedParity,fields_file,provenance,cold_export
from temporal_dose_v18 import ABS_TOL,REL_TOL
ROLES=('ONSET','STOP')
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
SEED=3679
NAMES=('Martin','Andrew','Samuel','Vincent')
NAME_IDS=(5780,6858,17100,18653)
MODES=('off',)
ARMS=('stock','slack_capped','phase_capped','sham_capped')
COLORS=('cyan','ivory','navy','plum')
COLOR_IDS=(36818,32630,23956,22802)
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
  ('unknown-person',b'Leo gave a note to Martin. Who gave the note?','giver',(('Leo','giver'),('Martin','receiver')),'witnessed'),
  ('ambiguous-giver',b'Martin or Andrew gave a note to Samuel. Who gave the note?','giver',(('Martin','giver'),('Andrew','giver'),('Samuel','receiver')),'ambiguous'),
  ('conflicting-giver',b'Martin gave a note to Andrew. Actually Samuel gave it. Who gave the note?','giver',(('Martin','giver'),('Samuel','giver'),('Andrew','receiver')),'conflict')):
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
 parity=ObservedParity(a.prior);raw_emit=emit
 def emit(r):
  parity.observe(r);raw_emit(r)
 req(all(sha(m.__file__)==h for m,h in(prior.PINS|orig.PINS).items()),'exact imported helper source guard')
 from source_pins import verify_pins
 verify_pins(a.repo)
 req(sha(Path(__file__).with_name('temporal_dose_v18.py'))=='f6a1a1c8ea4c8fedd4384d2b559f0745e9ab11470bc715649a0c971090a7c29b','exact engineering V18 byte copy')
 torch,Flat,Pair,GenerationCase,score_raw,nr,observe=orig.ar.source(a.repo,a.assets)
 torch.set_num_threads(1);torch.set_num_interop_threads(1);random.seed(SEED);np.random.seed(SEED);torch.manual_seed(SEED)
 start=time.monotonic();req(available()>=3400000 and shutil.disk_usage(a.out.parent).free>=4*1024**3,'bounded current resource/disk start')
 def guard():req(time.monotonic()-start<min(7190,int(os.environ.get("ASK_WAVE5_LIMIT_S","7200"))-10) and resource.getrusage(resource.RUSAGE_SELF).ru_maxrss<=2936012 and available()>=1572864 and shutil.disk_usage(a.out.parent).free>=1536*1024**2,'bounded fresh owner/resource/disk')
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
  emit(dict(stage='start',mode=a.mode,credit_arms=ARMS,seed=SEED,shared_credit_source='222ecf8da2bfefef2aa0f13bc231c1d1cec9347c',latest_shared_review='222ecf8da2bfefef2aa0f13bc231c1d1cec9347c',phase_candidate_source='fbec7b3ac05df0251311e45c0d14d34e2a2a40e9',source=orig.ar.RUNTIME,torch=torch.__version__,owner=pin,cases=rows,source_declaration=decl,transport_sha=sha(ct.__file__),typed_facet=True,independent=False,acquisition_checkpoints=(96,),exposed3679_causal_localization=True,current_within_run_owner=True,historical_raw_owner_equality_required=False,temporal_policy='V18-slot-prefix-stock-calibration',facet_source_sha=sha(sq.fs.__file__),facet_support_sha=sha(sq.sc.__file__)))
  writer=sw.ScopedWriter(core,events);controller=sq.QueryController(core,writer,'stable_role',emit);query=ct.ContextTransport(controller,a.mode,emit)
  def panel(ls,tag,mode=a.mode,controller=query,max_tokens=2):
   return orig.panel(core,Flat,ls,ids,nr,observe,GenerationCase,score_raw,tag,mode,controller,emit,guard,max_tokens=max_tokens)
  initial=panel([r for r in rows if not r['key'].startswith('B-') and r['split']!='negative'],'pre-A-same-mode')
  anchor,body=orig.anchor(core,rows,decl,initial,nr,SEED)
  emit(dict(stage='initial_anchor',sha256=anchor,body=body))
  req(nr.digest(core)==pin and not writer.rows and core.chemistry.tick==0,'pristine owner rollback')
  A=[r for r in rows if r['split']!='negative' and not r['key'].startswith('B-')]
  B=[r for r in rows if r['key'].startswith('B-')]
  if all(r['exact'] for r in initial.values()):
   emit(dict(stage='terminal',status='A_NOT_QUALIFIED',reason='already_all_exact_before_A',clock=0,B_started=False,release_permitted=False));return
  qualified_wave=None;post=None
  for wave in range(1,4):
   guard();schedule=[mapping[e.source_id]for e in rp.schedule(ae,(wave-1)%3+1)]
   req(len(schedule)==32 and all(r['split']=='train' for r in schedule),'train schedule')
   emit(dict(stage='wave_begin',wave=wave))
   orig.train_wave(core,Flat,schedule,Pair,wave,a.mode,writer,query,emit,nr,guard)
   req(core.chemistry.tick==320*wave,'native training clock')
   if wave==3:
    post=panel(A,f'post-A-{32*wave}')
    req(set(post)=={r['key']for r in A} and len(post)==24,'same complete 24 source checkpoint')
    exact=sum(r['exact']for r in post.values())
    emit(dict(stage='A_checkpoint',wave=wave,lessons=32*wave,clock=int(core.chemistry.tick),exact=exact,full_24=exact==24,owner=nr.digest(core)))
    if exact==24:qualified_wave=wave;break
  if qualified_wave is None:
   emit(dict(stage='terminal',status='A_NOT_QUALIFIED',mode=a.mode,initial_exacts=sum(r['exact']for r in initial.values()),exacts=sum(r['exact']for r in post.values()),clock=int(core.chemistry.tick),lessons=96,B_started=False,release_permitted=False));return
  WA=core.spiking_language_loop.w_projector.detach().clone();WA_sha=nr.data_sha256(WA)
  observed_W_parity=qualified_wave==3 and WA_sha=='b38047bc7eb4a500edd5aa77322f7b1a88f28f99a7f2aee604ec4fbcdd9702fa' and tensor_sha(WA)=='13375508fd599b27acc27036c0bca0ef9253be6b52358ad921b48457865d0487'
  emit(dict(stage='raw_A_W',data=raw_f32(WA),runtime_logical_sha=WA_sha))
  emit(dict(stage='A_qualified',owner=nr.digest(core),clock=int(core.chemistry.tick),rows=len(writer.rows),W=WA_sha,qualified_wave=qualified_wave,lessons=32*qualified_wave))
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
  rng_pin=hashlib.sha256(tg.numpy().tobytes()+repr(pg).encode()+ng[1].tobytes()+repr((ng[0],ng[2:])).encode()).hexdigest()
  observed_anchor_parity=dict(external_rng=rng_pin=='1e439f50bf61c7c410655504252581dbf58180ab1040704807ca01c27a6b43cd',bank=bank_A=='a38be0a9a02f9e3f7a347540777ea6cf45dca567c2250d346f97d5a55db81a9f',sidecar=side_A=='f16544e69f17f00a0dc696272c3f1f376db7cd006864704027d58d4a9d78be27',sidecar_records=rows_pin=='dffb0154bb51669e0833064193738a9239d52c0189f9e6d143c3299e36be0a91',epoch=epoch==104,clock=int(core.chemistry.tick)==960)
  def rng_digest():
   n=np.random.get_state();return hashlib.sha256(torch.get_rng_state().numpy().tobytes()+repr(random.getstate()).encode()+n[1].tobytes()+repr((n[0],n[2:])).encode()).hexdigest()
  def restore():
   req(query.lease is None and not writer.writer_active,'quiescent owner')
   core.load_runtime_state(saved,remove_missing_attributes=True)
   torch.set_rng_state(tg);random.setstate(pg);np.random.set_state(ng)
   writer.rows=rows_A
   writer._check(core)
   req(torch.equal(torch.get_rng_state(),tg) and random.getstate()==pg and ng[0]==np.random.get_state()[0] and np.array_equal(ng[1],np.random.get_state()[1]) and ng[2:]==np.random.get_state()[2:] and nr.digest(core)==initial_owner and nr.data_sha256(saved)==saved_sha and writer._digest_rows()==side_A and sw.capture_bank(writer.ro).digest()==bank_A and writer.registry.epoch==epoch and sidecar_snapshot(writer)==(rows_records,rows_pin),'exact acquired state/W/bank/sidecar restoration')
  # Full original observed receipt parity is descriptive and distinct from
  # historical whole owner hash. Current exact data-only snapshot is sole B anchor.
  parity_result=parity.result();emit(dict(stage='historical_observed_parity',**parity_result,prior_historical_owner='7467c347e3cba031ff6dacb5be69a5019b1beec074a56b27a08c94e82ecdee21',actual_current_owner=initial_owner,raw_owner_equal=initial_owner=='7467c347e3cba031ff6dacb5be69a5019b1beec074a56b27a08c94e82ecdee21',actual_raw_W=tensor_sha(WA),runtime_logical_W_sha=WA_sha,observed_W_parity=observed_W_parity,observed_anchor_parity=observed_anchor_parity,actual_external_rng=rng_pin,bank=bank_A,sidecar=side_A,epoch=epoch,sidecar_sha=rows_pin))
  field_dir=a.out.parent/'fields'
  ix=fields_file(field_dir,'actual_historical_A',saved,guard)
  req(ix['raw_owner']==initial_owner==saved_sha,'exact complete current raw owner field fingerprint')
  emit(dict(stage='historical_field_export',fields=ix,provenance=provenance(saved,parity.pair_ids),owner=initial_owner,raw_state_equality_claim=False))
  cold_export(core,saved,field_dir,restore,guard,lambda:nr.digest(core),lambda:tensor_sha(core.spiking_language_loop.w_projector),rng_digest,writer._digest_rows,lambda:sw.capture_bank(writer.ro).digest(),emit)
  restore()
  req(parity_result['all_observed_receipts_exact'] and observed_W_parity and all(observed_anchor_parity.values()),'original exact observed source/teacher/W/read/score/RNG/bank/sidecar checkpoint; no historical raw owner equality claim')
  emit(dict(stage='same_owner_anchor',owner=initial_owner,W=WA_sha,snapshot=saved_sha,bank=bank_A,sidecar=side_A,epoch=epoch,sidecar_records=rows_records,sidecar_sha=rows_pin,rng=rng_pin,clock=int(core.chemistry.tick),qualified_wave=qualified_wave,historical_raw_owner_equality_claim=False))
  outcomes={};ref=[];ref_writers=[];first_prewrite={};first_prep={}
  reference_anchor=dict(owner=initial_owner,raw_W_sha=tensor_sha(WA),runtime_logical_W_sha=WA_sha,clock=int(core.chemistry.tick),rng=rng_pin,bank=bank_A,sidecar=side_A,sidecar_sha=rows_pin,epoch=epoch)
  for arm in ARMS:
   guard();restore();emit(dict(stage='arm_start',arm=arm,owner=nr.digest(core),clock=int(core.chemistry.tick),sidecar=writer._digest_rows(),rng=rng_digest()))
   ledger=V18Ledger(ref,mapping,ref_writers,reference_anchor)if arm!='stock'else None
   def log(r):
    if arm=='stock' and r['stage']=='live_W':ref.append(r.copy())
    if arm=='stock' and r['stage']=='writer':ref_writers.append(r.copy())
    if r['stage']=='train_query' and arm not in first_prep:first_prep[arm]=sha_obj(r)
    if r['stage']=='live_W' and arm not in first_prewrite:
     first_prewrite[arm]=dict(scored=r['scored'],lesson_id=r['lesson_id'],position=r['position'],role=r['role'],target=r['target'],ticks=r['ticks'],W=r['w_before'],read=r.get('raw_prewrite_read',{}).get('sha256'),error=r.get('raw_prewrite_error',{}).get('sha256'),logits=r.get('raw_prewrite_logits',{}).get('sha256'))
    emit(dict(r,credit_arm=arm))
   query.emit=log
   try:
    for wave in range(qualified_wave+1,qualified_wave+4):
     guard();schedule=[mapping[e.source_id]for e in rp.schedule(be,wave-qualified_wave)]
     req(len(schedule)==32 and all(r['split']=='train'and r['key'].startswith('B-')for r in schedule),'B train schedule')
     log(dict(stage='wave_begin',wave=wave))
     scope=LiveScope(core.spiking_language_loop,Q,arm,log,**({} if arm=='stock' else dict(X=old_X,targets=targets,floor=floor,budget=ledger)))
     def observed(r):log(dict(r,pilot_mode=a.mode))
     with contextlib.ExitStack() as stack:
      stack.enter_context(writer.batch_scope(core,[x['key']for x in schedule],observed))
      stack.enter_context(query.scope(training=True))
      stack.enter_context(orig.a2917.observe_training(core,Flat,'primary3',schedule,wave,observed,nr,guard))
      t=orig.ar.train(core,Pair,schedule,wave,scope,observed,guard)
     req(t['physical_ticks']==320 and core.chemistry.tick==320*wave,'native continual training clock')
    dose=ledger.summary() if ledger is not None else None
    if dose is not None:log(dict(stage='dose_terminal',**dose))
    if ledger is None:
     req(len(ref)==192,'complete calibration slots')
     log(dict(stage='calibration_end',slots=len(ref),train_only=True,reference_anchor=reference_anchor,reference_sha=V18Ledger(ref,mapping,ref_writers,reference_anchor).reference_sha,reference=[dict(slot=canonical_slot(r.slot),actual=r.stock_actual,eventful=r.eventful,audit_sha=r.audit_sha)for r in references(ref,mapping,ref_writers)]))
     continue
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
    outcomes[arm]=dict(dose_qualified=dose['qualified'],event_mask_match=dose['event_mask_match'],physical_teacher_ticks_match=dose['all_physical_teacher_ticks_match'],reference_sha=dose['reference_sha'],dose_total=dose['total_actual'],dose_target=dose['total_target'],dose_per_phase=dose['actual'],phase_target=dose['target'],A_exact=sum(r['exact']for r in fa.values()),B_exact=sum(r['exact']for r in fb.values()),A_held=sum(r['exact']for r in fa.values()if r['split']=='heldout'),B_held=sum(r['exact']for r in fb.values()if r['split']=='heldout'),joint=all(r['exact']for r in list(fa.values())+list(fb.values())),final_owner=nr.digest(core),clock=int(core.chemistry.tick))
    log(dict(stage='arm_terminal',status='COMPLETE',**outcomes[arm]))
   finally:
    query.emit=emit;restore();emit(dict(stage='arm_restored',arm=arm,owner=nr.digest(core),bank=sw.capture_bank(writer.ro).digest(),sidecar=writer._digest_rows(),clock=int(core.chemistry.tick),rng=rng_digest()))
  import math
  qualified=len(outcomes)==3 and all(v['dose_qualified']for v in outcomes.values())
  matched_masks=len(outcomes)==3 and all(v['event_mask_match']for v in outcomes.values())
  matched_ticks=len(outcomes)==3 and all(v['physical_teacher_ticks_match']for v in outcomes.values())
  first_match=len(first_prewrite)==4 and first_prewrite['stock']['scored'] and all(v==first_prewrite['stock']for v in first_prewrite.values())
  prep_match=len(first_prep)==4 and all(v==first_prep['stock']for v in first_prep.values())
  if qualified:
   t=next(iter(outcomes.values()))['phase_target']
   qualified=all(max(v['dose_per_phase'][r]for v in outcomes.values())-min(v['dose_per_phase'][r]for v in outcomes.values())<=max(ABS_TOL,REL_TOL*t[r])for r in ROLES)
   qualified=qualified and max(v['dose_total']for v in outcomes.values())-min(v['dose_total']for v in outcomes.values())<=max(ABS_TOL,REL_TOL*math.fsum(t.values()))
  emit(dict(stage='terminal',status='COMPLETE',seed=SEED,clock=int(core.chemistry.tick),outcomes=outcomes,all_doses_qualified=qualified,all_event_masks_match=matched_masks,strict_path_qualified=qualified and matched_masks and first_match and prep_match,first_B_prewrite_exact_match=first_match,first_B_prep_exact_match=prep_match,first_B_prep=first_prep,first_B_prewrite=first_prewrite,all_physical_teacher_ticks_match=matched_ticks,exact_same_owner=True,final_owner=nr.digest(core),release_permitted=False,rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,wall_s=time.monotonic()-start))

 finally:
  if writer is not None:writer.close()
  core.close()
def main():
 p=argparse.ArgumentParser();p.add_argument('--repo',type=Path,required=True);p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--mode',choices=MODES,default='off');p.add_argument('--seed',type=int,choices=(3679,),required=True);p.add_argument('--prior',type=Path,default=Path(__file__).with_name('run3679')/'fresh3679.jsonl');a=p.parse_args()
 global SEED;SEED=a.seed
 a.repo=a.repo.resolve();a.assets=a.assets.resolve();req(not a.out.exists(),'unique output')
 written=0
 with a.out.open('x')as f:
  def emit(r):
   nonlocal written
   l=json.dumps(r,allow_nan=False,sort_keys=True,separators=(',',':'),ensure_ascii=True)+'\n';written+=len(l);req(written<=1200*1024**2,'evidence bound');f.write(l);f.flush()
  try:run(a,emit)
  except sw.AdmissionAbstention as e:emit(dict(stage='terminal',status='NOT_ACCEPTED',reason=str(e),discarded_disposable_owner=True,release_permitted=False))
  except BaseException as e:emit(dict(stage='terminal',status='FAIL',error_type=type(e).__name__,error=str(e),discarded_disposable_owner=True,release_permitted=False));raise
if __name__=='__main__':main()
