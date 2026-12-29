import json,gzip,sys,collections
from pathlib import Path
W=Path(sys.argv[1])
def read(p):return [json.loads(l)for l in p.open()]
def group(n):
 pending=collections.defaultdict(list);valid={};rest={}
 for x in n:
  if x['stage']=='free':pending[x['label']].append(x['row'])
  if x['stage']=='restore':
   rr=pending.pop(x['label']);assert x['exact'] and len(rr)==x['n'] and all(z['full_rank'][0]['full_vocabulary_count']==50257 for z in rr)
   valid[x['label']]=rr;rest[x['label']]=x['owner']
 return valid,rest
def metrics(rows):
 rows=[x for x in rows if x['family']=='A'];return {'n':len(rows),'exact':sum(x['exact_eos']for x in rows),'heldout':sum(x['exact_eos']and x['split']=='heldout'for x in rows),'available':sum(x['full_rank'][0]['eventful']for x in rows),'cases':[{k:x[k]for k in ('case_id','decision_ids','exact_eos','physical_ticks')}for x in rows]}
def one(seed):
 tag=f'{seed}-balanced';n=read(W/(tag+'-main.jsonl'));credit=read(W/(tag+'-credit.jsonl'))
 v,r=group(n);assert n[0]['runtime']=='c91c016ec8b575663ba53bac8a9e4cf8255dbcddfa8ef65fb87a01170051691a'
 path=Path(__file__).parent.parent/'architecture-provenance-cross'/f'{tag}-results'/f'{tag}-main.jsonl.gz'
 hist,_=group([json.loads(l)for l in gzip.open(path,'rt')]);parity={}
 for label in ('initial','after_A360'):
  if label in v:
   assert len(v[label])==len(hist[label]);parity[label]=sum(all(a[k]==b[k]for k in ('decision_ids','full_rank','physical_ticks','finish_reason','exact_eos'))for a,b in zip(v[label],hist[label]));assert parity[label]==len(v[label])
 ints={x['label']:x for x in n if x['stage']=='ach_intervention'}
 result={}
 for x in n:
  if x['stage']!='ach_restore':continue
  label=x['label'];iv=ints[label];stock=[z for z in v['after_A360']if z['family']=='A'];rr=v[label]
  assert x['exact'] and x['owner']==iv['before']==r['after_A360'] and r[label]==iv['after']
  assert iv['before']['clock']==iv['after']['clock'] and iv['phys_after']['ach']==iv['level']
  cr=[z for z in n if z['stage']=='ach_cross'and z['label']==label];assert len(cr)==len(rr)==len(stock)==8
  for a,b,z in zip(stock,rr,cr):
   assert a['case_id']==b['case_id']==z['case']
   assert z['raw_exact']==(a['prep'][0]['raw']['sha']==b['prep'][0]['raw']['sha'])
   assert z['selected_exact']==(a['prep'][0]['selected_ids']==b['prep'][0]['selected_ids'])
   assert z['read_exact']==(a['distributions'][0]['read']['sha']==b['distributions'][0]['read']['sha'])
  result[label]={'metrics':metrics(rr),'cross':cr,'receipt':iv,'ach_pre':[z['prep'][0]['chem_pre']['ach']for z in rr],'ach_post':[z['prep'][0]['ach_post']for z in rr],'ach_read':[z['distributions'][0]['ach']for z in rr]}
 tr=[x for x in n if x['stage']=='train'];source={stage:{'total':sum(z['stage']==stage for z in credit),'unqualified':sum(z['stage']==stage and not z['qualified']for z in credit)}for stage in ('cue_receipt','source_receipt')}
 return {'status':n[-1].get('status')if n[-1]['stage']=='summary'else 'partial','guard':(W/(tag+'-guard.log')).read_text(),'free':sum(map(len,v.values())),'eval_ticks':sum(z['physical_ticks']for rr in v.values()for z in rr),'train_ticks':sum(x['ticks']for x in tr),'updates':sum(y['updated']for x in tr for y in x['credits']),'stock':metrics(v.get('after_A360',[])),'parity':parity,'source':source,'arms':result,'panel_restores':len(v),'summary':n[-1]if n[-1]['stage']=='summary'else None}
print(json.dumps({s:one(s) for s in (1921,1961)},indent=2,allow_nan=False))
