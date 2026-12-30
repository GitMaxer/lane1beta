"""Frozen archived source adapters. No owner; stream raw only where compact audit lacks rows."""
from pathlib import Path
import base64,collections,gzip,hashlib,json
import numpy as np
from qualification import *
ROOT=Path(__file__).resolve().parents[2]
PERF=ROOT/'blue_hmce_performance';G10=ROOT/'blue_hmce_apical_onset'
RUNTIME='87de8c34fb581e97f4228445dc5b75fff2a8f55aed4d70156c842151322f6c71'
PIN_PATH=Path(__file__).with_name('ARCHIVE_PINS.json')
PINS=json.loads(PIN_PATH.read_text())
def load(path,pin):
 raw=path.read_bytes();req(sha(raw)==PINS[pin],'pinned archive '+pin)
 return json.loads(gzip.decompress(raw)if path.suffix=='.gz'else raw)
def raw_stream(path,pin):
 h=hashlib.sha256()
 with path.open('rb') as f:
  for line in f:
   req(line.endswith(b'\n'),'complete raw record');h.update(line);yield json.loads(line)
 req(h.hexdigest()==PINS[pin],'exact underlying raw '+pin)
def identity(study,seed,owner,w,tick,phase,rows,runtime=RUNTIME):
 sources=sorted((r['source'],r['split'],r['expected'])for r in rows)
 return dict(study=study,dataset_sha=sha(canonical(sources)),seed=seed,hardware='native_CPU_4x256',runtime=runtime,start_owner=owner,start_W=w,start_tick=tick,phase=phase)
def row_compact(r,audit_sha,*,hidden=False,direct=False):
 scores=r['scores'];frames=r['frames'];req(len(frames)==r['ticks'],'actual compact physical frame count')
 for x in scores:
  req(digest(x['score_sha'])and digest(x['feature_sha']),'actual compact score witness')
  if x['eventful']:req(x['read']and digest(x['read']['sha']),'actual eventful read hash')
  else:req(x['winner'] is None,'eventless no committed winner')
 req([x['winner']for x in scores if x['eventful']]==r['decision_ids'],'actual committed argmax sequence')
 return dict(source=r['key'],split=r['split'],expected=r['expected']or None,decisions=r['decision_ids'],events=[x['eventful']for x in scores],learned_eos=r.get('learned_eos',r.get('learned_eos_native_flag')),surface_exact=r['exact']is True,reported_exact=r['exact'],tick_dose=r['ticks'],join=dict(score=True,physical=all(digest(f['sha']['input'])for f in frames),audit_sha=audit_sha),hidden_teacher=hidden,direct_ref=r.get('ref')if direct else None,source_family=str(r['direct_template'])if direct else None)
def pairs(a,kind):
 return [p['keys']for p in a[kind]['pairs']]if kind in a else None
def common(study,boundary):
 return dict(schema='native-qualification-v1',study=study,claim_boundary=boundary,arms={},comparisons=[],independent_seed_replication=False)
def dose_train(lessons,ticks,scored,applied,protocol,auxiliary):
 return dict(kind='native_teacher_W_norm',lessons=lessons,ticks=ticks,positions=lessons*2,scored=scored,applied=applied,tolerance=0.,planned_protocol=protocol,auxiliary=auxiliary)
def p6():
 s=load(PERF/'P6/result.json.gz','P6');req(s['terminal']['status']=='COMPLETE'and len(s['complete_arms'])==6,'complete P6 actual arms')
 d=common('G5b/P6','V7 visible literal property; tests read geometry and native query rule, not hidden acquired direct knowledge.')
 for a,z in s['arms'].items():
  rr=s['rows'][a];pre=[row_compact(r,PINS['P6'])for r in rr['pre']];post=[row_compact(r,PINS['P6'])for r in rr['post']]
  tr=z['training'];q=z['row_conflict'];rest=z['restored'];req(rest['owner']==s['pristine_owner'] and rest['clock']==0,'P6 actual exact pristine restore')
  d['arms'][a]=dict(identity=identity(d['study'],3479,s['pristine_owner'],s['pristine_W'],0,'native_training',post),pre=pre,post=post,role_pairs=pairs(z['role_query_post'],'role_reversal'),query_pairs=pairs(z['role_query_post'],'query_contrast'),dose=dose_train(sum(r['lessons']for r in tr),sum(r['physical_ticks']for r in tr),sum(r['scored']for r in tr),sum(r['W_applied']for r in tr),'P6_fixed2waves',{k:sum(r[k]for r in tr)for k in ('mesh_encoder_applied','temporal_applied','mesh_applied')}),restored=True,complete=True,teacher_authority_absent=True,strict_direct_qualified=None,source_conflicts=q['cross_teacher_rows']+q['cross_route_rows'],coverage_match={})
 # Only actual verified 48-source coverage equivalence, not infer from same cohort.
 req(s['coverage_match']['all_source_coverage_equal']==48 and s['coverage_match']['known8_keyed']==s['coverage_match']['known8_sham']==8,'actual match route sham coverage')
 d['arms']['keyed']['coverage_match']['route_sham']=True
 cov=lambda arm:{r['key']:tuple((x['eligible'],x['fallback'])for x in r['reads'])for r in s['rows'][arm]['post']}
 d['arms']['combined']['coverage_match']['combined_sham']=cov('combined')==cov('combined_sham')
 d['arms']['global']['coverage_match']['combined_sham']=False # unkeyed vs keyed control, not a pure global sham
 # Other comparisons have different or unproven eligibility coverage.
 d['comparisons']=[dict(candidate='keyed',controls=['stock','route_sham'],control_roles={'stock':'stock','route_sham':'sham'}),dict(candidate='global',controls=['stock','combined_sham'],control_roles={'stock':'stock','combined_sham':'sham'}),dict(candidate='combined',controls=['stock','combined_sham'],control_roles={'stock':'stock','combined_sham':'sham'})]
 return d
def p7():
 s=load(PERF/'P7/result.json.gz','P7');req(s['terminal']['status']=='COMPLETE'and len(s['stage3_completed'])==len(s['zero_completed'])==3,'complete P7 actual arms')
 pre=[row_compact(r,PINS['P7'],hidden=True,direct=True)for r in s['rows']['direct_pristine']];post=[row_compact(r,PINS['P7'],hidden=True,direct=True)for r in s['rows']['reverified_direct']]
 dg=direct_gate(unique_rows(pre),unique_rows(post));req(set(dg['qualified'])==set(s['qualified_prior_map']),'independent strict direct acquisition set')
 direct=dict(dg,initial_owner=s['initial_owner'],acquired_owner=s['acquired']['owner'],source_count=len(pre))
 result=[]
 for phase in ('zero_relation','stage3'):
  d=common('G6/P7/'+phase,'Hidden badge acquired in independent direct phase; zero relation no teacher, stage3 explicitly supervised new relations; no denominators mixed.')
  d['direct_acquisition']=direct;d['direct_evidence']=dict(pristine=pre,acquired=post)
  for a in ('stock','geometry','sham'):
   zz=s['zero_relation'][a];zero=[row_compact(r,PINS['P7'],hidden=True)for r in s['rows']['zero_'+a]]
   if phase=='zero_relation':
    rs=zero;z=zz;tr=None;oldpre=post;oldpost=[];rest=s['zero_terminals'][a];conf=s['direct_training']['cross_ref_rows']+s['direct_training']['cross_teacher_rows'];dose=dict(kind='no_train',lessons=0,ticks=0,positions=0,scored=0,applied=0.,tolerance=0.,planned_protocol='zero_relation',auxiliary={})
    req(rest['owner']==s['acquired']['owner'] and rest['W']==s['acquired']['W'],'actual zero same acquired state')
   else:
    rr=s['rows']['stage3_'+a];z=s['stage3'][a]['relation'];tr=s['stage3'][a]['training'];rs=[row_compact(r,PINS['P7'],hidden=True)for r in rr['relation']];oldpre=post;oldpost=[row_compact(r,PINS['P7'],hidden=True,direct=True)for r in rr['direct_retention']];rest=s['stage3'][a]['restored'];conf=tr['cross_ref_rows']+tr['cross_teacher_rows'];dose=dose_train(tr['completed_lessons'],tr['completed_train_ticks'],tr['scored'],tr['W_applied'],'P7_fixed2waves',{k:tr[k]for k in ('mesh_encoder_applied','temporal_applied')})
    req(rest['owner']==s['acquired']['owner'] and rest['W']==s['acquired']['W']and rest['tick']==s['acquired']['tick'],'actual stage3 exact acquired restore')
   d['arms'][a]=dict(identity=identity(d['study'],3501,s['acquired']['owner'],s['acquired']['W'],s['acquired']['tick'],phase,rs),pre=zero if tr else [],post=rs,old_pre=oldpre,old_post=oldpost,role_pairs=pairs(z['role_query'],'role_reversal'),query_pairs=pairs(z['role_query'],'query_contrast'),dose=dose,restored=True,complete=True,teacher_authority_absent=True,strict_direct_qualified=bool(dg['qualified']),source_conflicts=conf,coverage_match={})
  if phase=='zero_relation':
   # All known same source transport qualification and unknown abstention from compact actual receipts.
   z=s['zero_relation'];req(z['geometry']['total']['transport_qualified']==z['sham']['total']['transport_qualified']==28,'actual geometry/sham coverage')
   d['arms']['geometry']['coverage_match']['sham']=True
  else:
   req(s['stage3']['geometry']['training']['transport_qualified']==s['stage3']['sham']['training']['transport_qualified']==96 and s['stage3']['geometry']['relation']['total']['transport_qualified']==s['stage3']['sham']['relation']['total']['transport_qualified']==28,'actual geometry/sham coverage')
   d['arms']['geometry']['coverage_match']['sham']=True
  d['comparisons']=[dict(candidate='geometry',controls=['stock','sham'],control_roles={'stock':'stock','sham':'sham'})];result.append(d)
 return result
def raw_panel(r,audit_sha):
 actual=r['actual'];n=actual['physical_ticks'];frames=[e for e in r['events']if e['stage']=='physical'];req(len(frames)==n,'actual physical frame count')
 ranks=r['ranks'];receipts=r['receipts'];req(len(ranks)==len(receipts),'actual rank/physical receipt count')
 for rank,rec in zip(ranks,receipts):
  b=base64.b64decode(rank['score_f32_b64'],validate=True);x=np.frombuffer(b,dtype='<f4');req(sha(b)==rank['score_f32_sha256'] and x.shape==(50257,)and np.isfinite(x).all() and rank['full_vocabulary_count']==50257,'actual full score hash')
  req(rank['position']==rec['position'] and rank['eventful']==rec['eventful']and rank['prefix']==rec['prefix'],'actual score/physical receipt join')
  if rank['eventful']:req(int(np.argmax(x))==rank['winner']==rec['argmax'],'actual native full vocab argmax')
  ft=[f['tick']for f in frames if not f['prep']and f['position']==rank['position']];req(ft==rec['physical_frame_ticks'],'actual native physical tick join')
  # Validate actual payload hashes of input/mesh and real decoder read when exposed.
  for f in frames:
   for fld in ('input','mesh','spikes'):
    z=f[fld];req(sha(base64.b64decode(z['b64'],validate=True))==z['sha256'],'actual physical tensor hash')
  if rank['eventful']:
   rs=[e['read']for e in r['events']if e['stage']=='decoder_component'and e['pos']==rank['position'] and e['prefix']==rank['prefix']]
   req(rs and all(sha(base64.b64decode(z['b64'],validate=True))==z['sha256']for z in rs),'actual decoder read bytes')
 req([x['winner']for x in ranks if x['eventful']]==actual['decision_ids'],'actual committed winner sequence')
 return dict(source=r['key'],split=r['split'],expected=r['expected']or None,decisions=actual['decision_ids'],events=[x['eventful']for x in ranks],learned_eos=actual['learned_eos'],surface_exact=bool(actual['content_exact'] and actual['native_surface_verified']),reported_exact=r['exact'],tick_dose=n,join=dict(score=True,physical=True,audit_sha=audit_sha),hidden_teacher=True,direct_ref=None,source_family=None)
def g10(raw):
 s=load(G10/'results/G10B_3567_AUDIT.json','G10');pan=collections.defaultdict(list);start=None;terminal=None;rest={};beg={}
 for r in raw_stream(raw,'G10_raw'):
  st=r['stage']
  if st=='start':start=r
  elif st=='panel':
   a=r['arm'];z=raw_panel(r,PINS['G10']);q=s['panels'][a][r['key']];req(z['decisions']==q['decision_ids']and z['reported_exact']==q['exact']and z['tick_dose']==q['ticks'],'actual G10 compact audit join')
   pan[a].append(z)
  elif st=='arm_start':beg[r['arm']]=r
  elif st=='arm_restored':rest[r['arm']]=r
  elif st=='terminal':terminal=r
 req(start['seed']==3567 and terminal['status']=='COMPLETE'and s['archive_sha']==PINS['G10_raw']and len(rest)==5 and all(len(v)==16 for v in pan.values()),'actual complete G10 raw and audit')
 d=common('G10b','Acquired source-keyed onset replay; held paraphrases same relation only, no pristine direct qualification. Native homonym pairs not role/query pairs.')
 for a,rs in pan.items():
  rr=rest[a];req(rr['owner']==terminal['owner']and rr['W']==terminal['W']and rr['tick']==960,'actual restored acquired G10 owner')
  # Exact acquired same-owner start from actual arm_start, which may have other name in raw.
  dose=s['replay_dose'][a];p=collections.defaultdict(list)
  for q in s['panels'][a].values():p[(q['pair'],q['split'])].append(q['source'])
  hp=[v for v in p.values()if len(v)==2]
  d['arms'][a]=dict(identity=identity(d['study'],3567,rr['owner'],rr['W'],960,'onset_replay',rs),pre=[],post=rs,old_pre=pan['no_replay_native'],old_post=rs,other_pairs=hp,dose=dict(kind='native_SWR_Frobenius',lessons=dose['updates'],ticks=0,positions=dose['updates'],scored=dose['updates'],applied=dose['sum'],tolerance=2e-6,planned_protocol='G10b_replay96x.01',auxiliary={'per_write_matched':True}),restored=True,complete=True,teacher_authority_absent=True,strict_direct_qualified=None,source_conflicts=None,coverage_match={})
 d['arms']['typed_replay']['coverage_match']['rotated_replay']=True
 d['arms']['typed_replay']['coverage_match']['native_duplicate_replay']=True
 d['comparisons']=[dict(candidate='typed_replay',controls=['no_replay_native','native_duplicate_replay','rotated_replay'],control_roles={'no_replay_native':'stock','native_duplicate_replay':'dose_control','rotated_replay':'sham'}),dict(candidate='no_replay_typed',controls=['no_replay_native'],control_roles={'no_replay_native':'stock'})]
 return d
def ask(raw,audit):
 s=load(audit,'Ask');pan=collections.defaultdict(list);start=None;terminal=None;rest={};cross=collections.defaultdict(lambda:collections.defaultdict(set))
 for r in raw_stream(raw,'Ask_raw'):
  st=r['stage']
  if st=='start':start=r
  elif st=='panel'and r['tag']in ('pre-first','post-first'):
   z=raw_panel(r,PINS['Ask']);actual=next(x for x in s['split_summary']['/'.join((r['mode'],r['tag'],r['split']))]['winners']if x[0]==r['key']);req(z['reported_exact']==actual[3]and z['decisions'][0]==actual[2],'actual Ask compact audit join')
   pan[(r['mode'],r['tag'])].append(z)
  elif st=='ca3_write':cross[r['arm']][r['selected']].add(tuple(r['response_content_ids']))
  elif st=='arm_restored':rest[r['mode']]=r
  elif st=='terminal':terminal=r
 req(s['qualified_complete']and s['stock_parity']and start['seed']==3739 and terminal['status']=='COMPLETE'and s['raw_sha256']==PINS['Ask_raw']and len(rest)==3,'actual completed Ask 3739 archive')
 d=common('Ask3739','External Wave5 independent BA first-block native hidden teacher acquisition, grammar supplied, held pair+template co-shift. No strict direct gate or second-block old-retention.')
 for a in ('stock','adaptive','sham'):
  pre=pan[(a,'pre-first')];post=pan[(a,'post-first')];req(len(pre)==len(post)==24,'actual same Ask source cohort')
  r=rest[a];req(r['owner']==start['owner']and r['W']==start['W']and r['clock']==0,'actual restored Ask same pristine owner')
  ks={z['source']for z in post};rp=[[k,k.replace('-sender-','-recipient-')]for k in sorted(ks)if '-sender-'in k and k.replace('-sender-','-recipient-')in ks]
  zs=[z for z in s['arm_summary']if z['mode']==a][0];tr=zs['dose'];d['arms'][a]=dict(identity=identity(d['study'],3739,start['owner'],start['W'],0,'BA_first_block',post,start['runtime']),pre=pre,post=post,role_pairs=rp,query_pairs=None,dose=dose_train(sum(x['lessons']for x in tr),sum(x['physical_ticks']for x in tr),sum(x['scored']for x in tr),sum(x['W_applied']for x in tr),'Ask3739_fixed3waves',{k:sum(x[k]for x in tr)for k in ('mesh_encoder_applied','temporal_applied','mesh_applied')}),restored=True,complete=True,teacher_authority_absent=True,strict_direct_qualified=None,source_conflicts=None,observed_cross_teacher_rows=sum(len(z)>1 for z in cross[a].values()),coverage_match={})
 d['comparisons']=[dict(candidate='adaptive',controls=['stock','sham'],control_roles={'stock':'stock','sham':'sham'})]
 return d
