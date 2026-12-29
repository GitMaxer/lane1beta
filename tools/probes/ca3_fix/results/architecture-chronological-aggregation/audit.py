import json,sys,collections
from pathlib import Path
W=Path(sys.argv[1])
def read(p):return [json.loads(l)for l in p.open()]
def group(n):
 pending=collections.defaultdict(list);valid={}
 for x in n:
  if x['stage']=='free':pending[x['label']].append(x['row'])
  if x['stage']=='restore':
   rr=pending.pop(x['label']);assert x['exact'] and len(rr)==x['n'] and all(z['full_rank'][0]['full_vocabulary_count']==50257 for z in rr)
   valid[x['label']]=rr
 return valid
def metrics(rows):
 out={}
 for r in rows:
  g=out.setdefault(r['family']+'/'+r['split'],{'n':0,'exact':0,'available':0})
  g['n']+=1;g['exact']+=bool(r['exact_eos']);g['available']+=bool(r['full_rank'][0]['eventful'])
 return out
def one(tag):
 n=read(W/(tag+'-main.jsonl'));credit=read(W/(tag+'-credit.jsonl'))
 v=group(n);assert n[0]['runtime']=='c91c016ec8b575663ba53bac8a9e4cf8255dbcddfa8ef65fb87a01170051691a'
 tr=[x for x in n if x['stage']=='train']
 for t in tr:
  assert t['ticks']>=120 and len(t['actual_schedule'])==12
  w=[x for x in credit if x['stage']=='learn' and x['wave']==t['wave']]
  assert len(w)==len(t['credits'])==24
  assert all(x['target']==y['target'] and x['updated']==y['updated']and x['frames']==y['frames']for x,y in zip(w,t['credits']))
 summaries={}
 for label,rows in v.items():
  g=collections.defaultdict(list)
  for row in rows:g[row['pair']].append(row)
  pairs=[]
  for key,rr in g.items():
   assert len(rr)==2
   a,b=rr;sa=[x['sdr']['sha']for x in a['cleanup']];sb=[x['sdr']['sha']for x in b['cleanup']]
   pairs.append({'pair':key,'both_exact':a['exact_eos']and b['exact_eos'],'source_sdr_equal':bool(sa)and sa==sb,'same_poles':a['prep'][0]['selected_ids']==b['prep'][0]['selected_ids'],'both_eventful':a['full_rank'][0]['eventful']and b['full_rank'][0]['eventful'],'source_ids':[[x['source_ids']for x in r['cleanup']]for r in rr],'negation_retained':[any(any(p.strip().lower()in ('not','no','never')for p in x['pieces'])for x in r['cleanup'])for r in rr]})
  ar=[z['distributions'][0]['aggregation']for z in rows]
  summaries[label]={'multipole':sum(bool(z and z['n']>1)for z in ar),'qualified_first_query':sum(bool(z and z['actual_sha']==r['distributions'][0]['query_sha'])for z,r in zip(ar,rows)),'aggregation_receipts':ar,'metrics':metrics(rows),'pairs':pairs,'rows':[{k:x[k]for k in ('case_id','decision_ids','exact_eos','physical_ticks')}for x in rows]}
 source={stage:{'total':sum(z['stage']==stage for z in credit),'unqualified':sum(z['stage']==stage and not z['qualified']for z in credit)}for stage in ('cue_receipt','source_receipt')}
 return {'status':n[-1].get('status')if n[-1]['stage']=='summary'else 'partial','guard':(W/(tag+'-guard.log')).read_text(),'free':sum(map(len,v.values())),'eval_ticks':sum(z['physical_ticks']for rr in v.values()for z in rr),'train_ticks':sum(x['ticks']for x in tr),'updates':sum(y['updated']for x in tr for y in x['credits']),'source':source,'panels':summaries,'schedule':[t['actual_schedule'] for t in tr],'start':n[0],'summary':n[-1]if n[-1]['stage']=='summary'else None}
a={f'{s}-{m}':one(f'{s}-{m}')for s in (2203,2213)for m in ('stock','sorted','ordered')}
for s in (2203,2213):
 x=a[f'{s}-stock']
 aa=read(W/f'{s}-stock-main.jsonl')
 va=group(aa)
 for m in ('sorted','ordered'):
  y=a[f'{s}-{m}'];assert x['start']['cases']==y['start']['cases'] and x['start']['owner']==y['start']['owner'] and x['schedule']==y['schedule']
  bb=read(W/f'{s}-{m}-main.jsonl');vb=group(bb)
  parity={}
  for label in ('initial','after_A360'):
   rr,ss=va[label],vb[label]
   assert [r['case_id']for r in rr]==[r['case_id']for r in ss]
   parity[label]={'n':len(rr),**{k:sum(r[k]==t[k]for r,t in zip(rr,ss))for k in ('decision_ids','full_rank','physical_ticks','exact_eos')},
   'raw_sha':sum(r['prep'][0]['raw']['sha']==t['prep'][0]['raw']['sha']for r,t in zip(rr,ss)),
   'selected':sum(r['prep'][0]['selected_ids']==t['prep'][0]['selected_ids']for r,t in zip(rr,ss)),
   'chosen_sha':sum(r['prep'][0]['chosen']['sha']==t['prep'][0]['chosen']['sha']for r,t in zip(rr,ss)),
   'read_sha':sum(r['distributions'][0]['read']['sha']==t['distributions'][0]['read']['sha']for r,t in zip(rr,ss))}
  y['stock_parity']=parity
print(json.dumps(a,indent=2,allow_nan=False))
