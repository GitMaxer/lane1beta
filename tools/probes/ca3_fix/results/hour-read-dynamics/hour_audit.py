"""Audit actual same-owner local writer factorial, independent panel and quiet controls.
Read-only detached geometry: never reconstruct unavailable/different window cases.
"""
import json,sys,collections,statistics,math
from pathlib import Path
import torch
import torch.nn.functional as F
from ziwago.organism.trainer_handoff import data_sha256 as sha
torch.set_num_threads(1)
root=Path(sys.argv[1])
prior=Path(sys.argv[2])
def load(p):return [json.loads(l)for l in p.read_text().splitlines()]
hist={(x['label'],x['case']):x['row']for x in load(prior)if x['stage']=='free'}
blocks={'afferent':(0,64),'history':(64,128),'binding':(128,384),'projected':(384,512),'rate':(512,516)}
def mean(x):return statistics.mean(x)if x else None
def decode_u(m,a):
 f=m[:,:,None]*a
 pool=F.adaptive_avg_pool1d(f.movedim(0,-1),4).movedim(-1,0).contiguous()
 return F.normalize(pool.sum((0,1)),dim=0)
def source_cross(old,new):
 base={'old_eventful':old['eventful'],'new_eventful':new['eventful'],'old_qualified':old['qualified'],'new_qualified':new['qualified'],'old_ticks':len(old['ticks']),'new_ticks':len(new['ticks']),'status':'unavailable'}
 if not(old['eventful']and new['eventful']):return base
 if not(old['qualified'] and new['qualified']):return base|{'status':'native_u_mismatch'}
 m0=torch.tensor(old['mass'],dtype=torch.float32);m1=torch.tensor(new['mass'],dtype=torch.float32)
 a0=torch.tensor(old['afferents'],dtype=torch.float32);a1=torch.tensor(new['afferents'],dtype=torch.float32)
 u0=decode_u(m0,a0);u1=decode_u(m1,a1)
 if sha(u0)!=old['native_u_sha']or sha(u1)!=new['native_u_sha']:
  return base|{'status':'detached_rebuild_hash_mismatch','old_abs':float((u0-torch.tensor(old['native_u'])).abs().max()),'new_abs':float((u1-torch.tensor(new['native_u'])).abs().max())}
 dist=lambda x,y:float((x.double()-y.double()).norm())
 base|={'old_zone_mass':m0.sum(0).tolist(),'new_zone_mass':m1.sum(0).tolist(),'u_delta':dist(u0,u1),'u_cos':float(F.cosine_similarity(u0,u1,dim=0)),'native_rebuild_exact':True}
 if len(m0)!=len(m1):return base|{'status':'different_native_dwell_length'}
 # Inactive native columns carry zero-filled afferent slots, not observations.
 # Require both directions of the cross to have observed nonzero afferents
 # wherever the partner has positive final-zone source mass.
 if bool(((m1>0)&(~a0.ne(0).any(-1))).any() or ((m0>0)&(~a1.ne(0).any(-1))).any()):
  return base|{'status':'cross_support_unobserved','mass_post_without_old_afferent':int(((m1>0)&(~a0.ne(0).any(-1))).sum()),'mass_pre_without_new_afferent':int(((m0>0)&(~a1.ne(0).any(-1))).sum())}
 uc=decode_u(m1,a0);ua=decode_u(m0,a1)
 return base|{'status':'qualified','mass_cross_delta':dist(uc,u0),'afferent_cross_delta':dist(ua,u0),'mass_cross_to_actual_post':dist(uc,u1),'afferent_cross_to_actual_post':dist(ua,u1),'whole_afferents_equal':bool(torch.equal(a0,a1)),'whole_mass_equal':bool(torch.equal(m0,m1))}

def metrics(rows,pre,source,sourcepre,cross):
 z={'n':len(rows),'ticks':sum(x['row']['physical_ticks']for x in rows),'available':sum(x['row']['full_rank'][0]['eventful']for x in rows),'immediate_EOS':sum(x['row']['immediate_eos']for x in rows),'families':{},'case_source':[]}
 cv={v['case']:v for v in cross}
 for v in rows:
  p=pre[v['case']];b=v['row'];d=p['distributions'][0];e=b['distributions'][0]
  q={'case':v['case'],'family':b['family'],'available':e['eventful'],'exact':b['exact_eos'],'raw_query_equal':p['prep'][0]['raw']['sha']==b['prep'][0]['raw']['sha'],'chosen_query_equal':p['prep'][0]['chosen']['sha']==b['prep'][0]['chosen']['sha'],'first_query_equal':d['query_sha']==e['query_sha'],'pole_vector_equal':[v['sha']for v in p['prep'][0]['poles']]==[v['sha']for v in b['prep'][0]['poles']],'source_cross':source_cross(sourcepre[v['case']],source[v['case']])}
  if d['eventful']and e['eventful']:
   dx=torch.tensor(d['read']['values'],dtype=torch.float64)-torch.tensor(e['read']['values'],dtype=torch.float64);ss=float(dx.square().sum())
   q['block_fractions']={k:float(dx[i:j].square().sum())/ss if ss else 0. for k,(i,j)in blocks.items()}
  z['case_source'].append(q)
 for fam in ('A','B'):
  f=[v['row']for v in rows if v['row']['family']==fam];cs=[v for v in z['case_source']if v['family']==fam];cr=[x for x in cv.values()if x['case'].startswith(fam)and x['status']=='qualified']
  z['families'][fam]={'exact':sum(x['exact_eos']for x in f),'heldout_exact':sum(x['exact_eos']and x['split']=='heldout'for x in f),'available':sum(x['full_rank'][0]['eventful']for x in f),'per_color':{x['case_id'].rsplit('-',1)[-1]:sum(v['case_id'].endswith('-'+x['case_id'].rsplit('-',1)[-1])and v['exact_eos']for v in f)for x in f},'first_token_histogram':dict(collections.Counter(str(x['decision_ids'][0])for x in f if x['decision_ids'])),'chosen_query_equal':sum(v['chosen_query_equal']for v in cs),'pole_vector_equal':sum(v['pole_vector_equal']for v in cs),'cross_status':dict(collections.Counter(v['source_cross']['status']for v in cs)),'avg_u_drift':mean([v['source_cross']['u_delta']for v in cs if 'u_delta'in v['source_cross']]),'wrong_avg_afferent_history_binding_fraction':mean([sum(v['block_fractions'][k]for k in ('afferent','history','binding'))for v in cs if not v['exact'] and 'block_fractions'in v]),'Wread_cross_n':len(cr),'Wread_rank1':{k:sum(v['scores'][k]['rank']==1 for v in cr)for k in ('Wpre_Rpre','Wpre_Rpost','Wpost_Rpre','Wpost_Rpost')},'rows':[{'case':v['case_id'],'decisions':v['decision_ids'],'exact':v['exact_eos'],'available':v['full_rank'][0]['eventful'],'rank':v['full_rank'][0]['rank'],'margin':v['full_rank'][0]['margin']}for v in f]}
 return z
def audit(tag):
 r=load(root/(tag+'-native.jsonl'));c=load(root/(tag+'-credit.jsonl'));end=r[-1]
 qguard=(root/(tag+'.guard')).read_text();assert end['stage']=='summary'and end['status']=='complete'and 'exit 0'in qguard
 assert r[0]['runtime']=='c91c016ec8b575663ba53bac8a9e4cf8255dbcddfa8ef65fb87a01170051691a'
 free=[x for x in r if x['stage']=='free'];train=[x for x in r if x['stage']=='train'];restores=[x for x in r if x['stage']=='restore']
 assert all(x['exact']for x in restores)
 s={'summary':end,'free':len(free),'eval_ticks':sum(x['row']['physical_ticks']for x in free),'training_ticks':sum(x['ticks']for x in train),'updates':sum(y['updated']for x in train for y in x['credits']),'restores':len(restores),'arms':{},'quiet':{},'guard':qguard}
 gate=next(x for x in r if x['stage']=='A_gate');pre={x['case']:x['row']for x in free if x['label']=='after_A360'};sourcepre={x['case']:x for x in c if x['stage']=='source_receipt'and x['label']=='after_A360'}
 assert len(pre)==len(sourcepre)==16
 s['source_observation_count']=sum(v['stage']=='source_receipt'for v in c);s['source_observation_unqualified']=sum(v['stage']=='source_receipt'and not v['qualified']for v in c)
 if not gate['passed']:return s
 assert gate['owner']==end['owner']
 for arm in end['B_fixed_endpoints']:
  rr=[x for x in r if x['stage']=='same_owner_gate'and x['arm']==arm];ar=[x for x in r if x['stage']=='arm_restore'and x['arm']==arm]
  assert len(rr)==len(ar)==1 and rr[0]['exact_raw']==16 and rr[0]['owner_exact'] and ar[0]['exact'] and ar[0]['owner']==rr[0]['owner']==gate['owner']
  assert {x['case']:x['row']for x in free if x['label']=='preB_repeat'and x['arm']==arm}==pre
  s['arms'][arm]={}
  if tag.endswith('rehearsal'):
   ii=[v for v in r if v['stage']=='interlude' and v['arm']==arm]
   s.setdefault('interludes',{})[arm]=ii
   for v in ii:
    if v['qualified']:
     assert v['ticks']==40
     if arm=='age-sham':assert v['durable_before']==v['durable_after']
     if arm=='rehearsal-Wfrozen':assert v['durable_before']['W']==v['durable_after']['W']
    if arm.startswith('rehearsal'):
     w=6+v['dose_before']//120
     q=[x for x in c if x['stage']=='learn' and x['arm']==arm and x['wave']==w]
     if v['qualified']:assert len(q)==8 and all(x['rehearsal']for x in q)
     if arm=='rehearsal-Wfrozen':assert all(not x['updated']or x['change']['rehearsal_W_block']and x['change']['applied']==0 for x in q)
  for dose in end['B_fixed_endpoints'][arm]:
   lab='after_B'+dose;rows=[x for x in free if x['label']==lab and x['arm']==arm]
   assert len(rows)==16
   sr={x['case']:x for x in c if x['stage']=='source_receipt'and x['label']==lab and x['arm']==arm};assert len(sr)==16
   cross=[x for x in r if x['stage']=='cross'and x['label']==lab and x['arm']==arm];assert len(cross)==16
   z=metrics(rows,pre,sr,sourcepre,cross)
   wave=3+int(dose)//120
   q=[v for v in c if v['stage']=='learn'and v['arm']==arm and v['wave']==wave];assert len(q)==24
   up=[v for v in q if v['updated']];assert all(v['eventful']and v['bound']and v['change']for v in up)
   loc=next(v for v in c if v['stage']=='local_weight_audit'and v['wave']==wave and v['arm']==arm)
   rep=next(v for v in c if v['stage']=='span_audit'and v['wave']==wave and v['arm']==arm)
   assert rep['representation_exact']
   for v in up:
    ch=v['change'];f=1.
    if v['role']=='CONTINUE'and ch['original_norm']>0 and ch['residual_norm']>0:f=min(4.,max(1.,(ch['original_norm']/ch['residual_norm'])**2))
    assert abs(ch['factor']-f)<1e-6 and (not ch['skip']or(v['role']=='STOP'and v['pre']['winner']==50256 and ch['applied']==0))
   z.update(scored=len(up),content_scored=sum(v['role']=='CONTINUE'for v in up),W_delta_sum=sum(v['change']['applied']for v in up),STOP_W_delta_sum=sum(v['change']['applied']for v in up if v['role']=='STOP'),skipped_STOP=sum(v['change']['skip']for v in up),local_audit=loc,protected_span_audit=rep,native_historical_exact=sum(hist.get((lab,v['case']))==v['row']for v in rows)if tag.startswith('seed1883') else None)
   s['arms'][arm][dose]=z
   if tag.endswith('quiet'):
    bsrc=sr;qpre={v['case']:v['row']for v in rows}
    for ticks in (2,4):
     qlabel=f'{lab}_q{ticks}';rr=[v for v in r if v['stage']=='quiet'and v['label']==qlabel]
     if not rr:continue
     restored=next(v for v in r if v['stage']=='quiet_restore'and v['label']==qlabel);assert restored['exact']and restored['owner']==rr[0]['before']
     if not rr[0]['qualified']:
      s['quiet'][qlabel]={'qualified':False,'reason':'durable changed or nonawake', 'receipt':rr[0]};continue
     qrows=[v for v in free if v['label']==qlabel];assert len(qrows)==16
     qsr={v['case']:v for v in c if v['stage']=='source_receipt'and v['label']==qlabel};assert len(qsr)==16
     qc=[v for v in r if v['stage']=='cross'and v['label']==qlabel];assert len(qc)==16
     s['quiet'][qlabel]=metrics(qrows,qpre,qsr,bsrc,qc)|{'qualified':True,'receipt':rr[0]}
 return s
out={}
for tag in sys.argv[3:]:
 out[tag]=audit(tag)
print(json.dumps(out,indent=2,allow_nan=False))
