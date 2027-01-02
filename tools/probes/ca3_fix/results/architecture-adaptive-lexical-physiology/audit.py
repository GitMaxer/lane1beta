import json,gzip,sys,collections,statistics
from pathlib import Path
W=Path(sys.argv[1])
def read(p):return[json.loads(l)for l in p.open()]
def group(n):
 pending=collections.defaultdict(list);valid={};rest={}
 for x in n:
  if x['stage']=='free':pending[x['label']].append(x['row'])
  if x['stage']=='restore':
   rr=pending.pop(x['label']);assert x['exact'] and len(rr)==x['n'] and all(z['full_rank'][0]['full_vocabulary_count']==50257 for z in rr)
   valid[x['label']]=rr;rest[x['label']]=x['owner']
 return valid,rest
def metrics(rows):
 return {'n':len(rows),'exact':sum(z['exact_eos']for z in rows),'heldout':sum(z['exact_eos']and z['split']=='heldout'for z in rows),'available':sum(z['full_rank'][0]['eventful']for z in rows)}
def one(tag):
 n=read(W/(tag+'-main.jsonl'));credit=read(W/(tag+'-credit.jsonl'))
 v,r=group(n);assert n[0]['runtime']=='c91c016ec8b575663ba53bac8a9e4cf8255dbcddfa8ef65fb87a01170051691a'
 path=Path(__file__).parent.parent/'architecture-adaptive-lexical-prototype'/f'{tag}-results'/f'{tag}-main.jsonl.gz'
 hist,_=group([json.loads(l)for l in gzip.open(path,'rt')]);parity={}
 for label in ('initial','after_A360'):
  rr,ss=v[label],hist[label];assert len(rr)==len(ss)==16
  parity[label]=sum(all(a[k]==b[k]for k in ('decision_ids','full_rank','physical_ticks','finish_reason','exact_eos'))for a,b in zip(rr,ss))
  assert parity[label]==16
 stock=[z for z in v['after_A360']if z['family']=='A']
 need=[z for z in stock if z['finish_reason']=='no_mesh_event'and not z['full_rank'][0]['eventful']and not z['decision_ids']]
 rec=next(x for x in n if x['stage']=='retry_scope');assert rec['cases']==[z['case_id']for z in need]
 ints={x['label']:x for x in n if x['stage']=='intervention'};result={}
 for x in n:
  if x['stage']!='intervention_restore':continue
  label=x['label'];iv=ints[label]
  assert x['exact']and x['owner']==iv['before']==r['after_A360']
  if not iv['qualified']:continue
  assert iv['durable_after']==iv['durable_before'] and iv['after']['clock']-iv['before']['clock']==iv['ticks'] and r[label]==iv['after']
  rr=v[label];assert [z['case_id']for z in rr]==rec['cases']
  cr=[]
  for a,b in zip(need,rr):
   cr.append({'case':a['case_id'],'stock_spikes':sum(z['spikes']for z in a['neural']),'alt_spikes':sum(z['spikes']for z in b['neural']),'stock_max_margin':max(z['max_voltage_margin']for z in a['neural']),'alt_max_margin':max(z['max_voltage_margin']for z in b['neural']),'available':b['full_rank'][0]['eventful'],'exact':b['exact_eos'],'raw_same':a['prep'][0]['raw']['sha']==b['prep'][0]['raw']['sha'],'chosen_same':a['prep'][0]['chosen']['sha']==b['prep'][0]['chosen']['sha']})
  d={z['case_id']:z for z in rr}
  result[label]={'retry':metrics(rr),'combined':metrics([d.get(z['case_id'],z)for z in stock]),'receipts':cr,'intervention':iv}
 tr=[x for x in n if x['stage']=='train'];source={stage:{'total':sum(z['stage']==stage for z in credit),'unqualified':sum(z['stage']==stage and not z['qualified']for z in credit)}for stage in ('cue_receipt','source_receipt')}
 return {'status':n[-1]['status'],'guard':(W/(tag+'-guard.log')).read_text(),'free':sum(map(len,v.values())),'eval_ticks':sum(z['physical_ticks']for rr in v.values()for z in rr),'train_ticks':sum(x['ticks']for x in tr),'updates':sum(y['updated']for x in tr for y in x['credits']),'stock':metrics(stock),'need':rec['cases'],'parity':parity,'source':source,'arms':result}
print(json.dumps({f'{s}-{m}':one(f'{s}-{m}')for s,m in ((2179,'intact'),(2183,'intact'),(2179,'stock'))},indent=2,allow_nan=False))
