"""Audit A-only native order and passive teacher credits; not a new physical run."""
import collections,gzip,json,sys,statistics
from pathlib import Path
import numpy as np
root=Path(sys.argv[1]);historic=Path(sys.argv[2]) if len(sys.argv)>2 else None
tags=('1901-balanced','1901-mirrored','1901-blocked','1883-balanced','1907-balanced','1907-mirrored','1913-balanced','1913-mirrored')
def read(p):
 if not p.exists():return []
 op=gzip.open if p.suffix=='.gz' else open
 with op(p,'rt')as f:
  rows=[]
  for line in f:
   try:rows.append(json.loads(line))
   except json.JSONDecodeError:pass
  return rows
def mean(x):return statistics.mean(x)if x else None
def summarize(rows):
 a=[r for r in rows if r['family']=='A']
 return {'A_exact':sum(x['exact_eos']for x in a),'heldout':sum(x['exact_eos'] and x['split']=='heldout'for x in a),'available':sum(x['full_rank'][0]['eventful']for x in a),'teacherforced_eos_not_free':False,'colors':{j:{'exact':sum(x['exact_eos']for x in a if x['case_id'].endswith(j)), 'available':sum(x['full_rank'][0]['eventful']for x in a if x['case_id'].endswith(j)),'onset_correct':sum(x['first_correct']for x in a if x['case_id'].endswith(j)),'correct_prefix_EOS':sum(x['first_correct']and x['learned_eos'] and x['decision_ids']==[x['target'],50256]for x in a if x['case_id'].endswith(j))}for j in ('tan','red')},'rows':[{'case':x['case_id'],'output':x['decision_ids'],'exact':x['exact_eos'],'available':x['full_rank'][0]['eventful'],'rank':x['full_rank'][0]['rank'],'margin':x['full_rank'][0]['margin']}for x in a]}
def panels(n):
 pending=collections.defaultdict(list);valid={};restores={}
 for x in n:
  if x['stage']=='free':pending[x['label']].append(x['row'])
  elif x['stage']=='restore':
   key=x['label'];rr=pending.pop(key)
   assert x['exact'] and len(rr)==x['n']==16 and len({r['case_id']for r in rr})==16
   assert all(d['full_vocabulary_count']==50257 for r in rr for d in r['full_rank'])
   valid[key]=rr;restores[key]=x
 return valid,restores,sum(map(len,pending.values()))
def geometry(v,c):
 cues={(x['label'],x['case']):x for x in c if x['stage']=='cue_receipt'}
 result={}
 for lab,rs in v.items():
  rr={x['case_id']:x for x in rs if x['family']=='A'}
  pp=[]
  for k,x in rr.items():
   if not k.endswith('tan'):continue
   y=rr[k[:-3]+'red'];xp=x['prep'][0];yp=y['prep'][0];xd=x['distributions'][0];yd=y['distributions'][0]
   def l2(a,b):return float(np.linalg.norm(np.array(a)-np.array(b)))
   z={'template':k[:-4], 'pole_tan':xp['selected_ids'],'pole_red':yp['selected_ids'],'query_l2':l2(xp['chosen']['values'],yp['chosen']['values']), 'read_l2':l2(xd['read']['values'],yd['read']['values']),'scores_exact':xd['score_sha']==yd['score_sha'],'tan_rank':x['full_rank'][0]['rank'],'red_rank':y['full_rank'][0]['rank'],'tan_margin':x['full_rank'][0]['margin'],'red_margin':y['full_rank'][0]['margin']}
   u=cues.get((lab,k));w=cues.get((lab,k[:-3]+'red'))
   if u and w:
    assert u['qualified'] and w['qualified']
    z['source_l2']={j:l2(u['sources'][j]['values'],w['sources'][j]['values'])for j in u['sources']}
   pp.append(z)
  result[lab]=pp
 return result
def teacher_summary(cc):
 s={}
 for wave in (1,2,3):
  ww=[x for x in cc if x['wave']==wave]; ss={}
  for role,key in [('CONTINUE',25706),('CONTINUE',2266),('STOP',25706),('STOP',2266)]:
   subset=[x for x in ww if x['role']==role and (x['target'] if role=='CONTINUE' else x['prefix'][0])==key]
   ev=[x for x in subset if x['eventful']];upd=[x for x in ev if x['updated']]
   assert all(x['bound']for x in subset)
   assert all(x['change']is not None for x in upd)
   d={'positions':len(subset),'eventful':len(ev),'updated':len(upd),'pre_rank1':sum(x['pre']['rank']==1 for x in ev),'post_same_read_rank1':sum(x['post_same_read']['rank']==1 for x in upd),'mean_pre_target_margin':mean([x['pre']['margin']for x in ev]),'mean_post_same_read_target_margin':mean([x['post_same_read']['margin']for x in upd]),'mean_realized_target_margin_delta':mean([x['post_same_read']['margin']-x['pre']['margin']for x in upd]),'mean_gain':mean([x['change']['native_gain']for x in upd]),'sum_rounded_W_delta':sum(x['change']['applied']for x in upd),'col_delta_norm_sums':[sum(x['change']['tan_red_eos_delta_norms'][i]for x in upd)for i in range(3)]}
   if role=='CONTINUE':
    sign=1 if key==25706 else -1
    d['mean_pre_class_margin']=mean([sign*x['pre']['tan_minus_red']for x in ev]);d['mean_post_class_margin']=mean([sign*x['post_same_read']['tan_minus_red']for x in upd])
   ss[role+'/'+('tan'if key==25706 else 'red')]=d
  s[str(wave)]=ss
 return s
def detached_writer_effect(cc,rows):
 # Actual realized delta in three columns, evaluated against each final A360 onset read.
 # This is detached attribution only; each observed read was generated after training.
 if not rows:return None
 out={}
 for r in rows:
  if r['family']!='A' or not r['distributions'][0]['eventful']:continue
  rr=np.array(r['distributions'][0]['read']['values'],dtype=np.float64)
  sign=1 if r['target']==25706 else -1
  by=collections.defaultdict(list)
  for x in cc:
   if not x['updated']:continue
   delta=np.array(x['change']['actual_delta_values'],dtype=np.float64)
   assert delta.shape==(len(rr),3)
   src=x['target']if x['role']=='CONTINUE'else x['prefix'][0]
   by[(x['wave'],x['role'],'tan'if src==25706 else 'red')].append(float(sign*rr@(delta[:,0]-delta[:,1])))
  out[r['case_id']]={'target_class_margin_contribution':{'/'.join(map(str,k)):sum(v)for k,v in by.items()}}
 return out
def one(tag):
 n=read(root/(tag+'-native.jsonl'));c=read(root/(tag+'-credit.jsonl'))
 if not n:return {'status':'no receipts'}
 assert n[0]['runtime']=='c91c016ec8b575663ba53bac8a9e4cf8255dbcddfa8ef65fb87a01170051691a'
 v,r,partial=panels(n);tr=[x for x in n if x['stage']=='train'];cc=[x for x in c if x['stage']=='learn']
 for t in tr:
  assert t['family']=='A' and t['ticks']==120 and len(t['actual_schedule'])==12
  assert set(collections.Counter(t['actual_schedule']).values())=={3}
  w=[x for x in cc if x['wave']==t['wave']]
  assert len(w)==len(t['credits'])==24
  assert all(x['target']==y['target']and x['updated']==y['updated']and x['frames']==y['frames']for x,y in zip(w,t['credits']))
 gfile=root/(tag+'.guard')
 result={'status':n[-1].get('status')if n[-1]['stage']=='summary'else 'partial','initial_owner':n[0]['owner'],'guard':gfile.read_text()if gfile.exists()else '', 'partial_free':partial, 'free':sum(map(len,v.values())), 'eval_ticks':sum(x['physical_ticks'] for rows in v.values()for x in rows), 'train_ticks':sum(x['ticks']for x in tr),'updates':sum(y['updated']for x in tr for y in x['credits']), 'restored_panels':len(v),'panels':{b:summarize(rows)for b,rows in v.items()},'geometry':geometry(v,c),'teacher':teacher_summary(cc),'teacher_receipts':len(cc),'qualified_teacher_eventful':sum(x['eventful'] and x['bound'] for x in cc),'detached_writer_contribution':detached_writer_effect(cc,v.get('after_A360'))}
 for stage in ('cue_receipt','source_receipt'):
  rr=[x for x in c if x['stage']==stage]
  result[stage]={'total':len(rr),'unqualified':sum(not x['qualified']for x in rr)}
 if 'read_cue-off_A360' in v:
  assert r['after_A360']['owner']==r['read_cue-off_A360']['owner']
  calls=[x for x in c if x['stage']=='initial_cue_omission']
  assert len(calls)==sum(len(x['distributions'])for x in v['read_cue-off_A360'])
  assert all(x['actual_tdr_norm']==0. and x['actual_vocab']==50257 and x['actual_readout_count']==len(x['selected'])for x in calls)
  result['read_omission']={'actual_calls':len(calls),'selected_counts':sorted({x['actual_readout_count']for x in calls}),'owner_exact':True}
 if historic and tag in ('1901-balanced','1883-balanced'):
  seed=tag.split('-')[0];hv,hr,_=panels([x for x in read(historic/(seed+'-results')/(seed+'-native.jsonl.gz')) if x.get('label')in ('initial','after_A360') and x.get('arm')=='control'])
  result['historical_parity']={p:{'raw_exact':sum(x==y for x,y in zip(v[p],hv[p])),'owner_exact':r[p]['owner']==hr[p]['owner']}for p in ('initial','after_A360')if p in v and p in hv}
 return result
d={t:one(t)for t in tags}
for seed in ('1901','1907','1913'):
 r=[d[t]['initial_owner']for t in tags if t.startswith(seed+'-')and 'initial_owner'in d[t]]
 if r:assert all(x==r[0]for x in r)
print(json.dumps(d,indent=2,allow_nan=False))
