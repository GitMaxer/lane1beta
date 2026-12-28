"""Audit complete physically restored panels and exact same-owner TDR phase comparisons."""
import collections,gzip,json,sys
from pathlib import Path
root=Path(sys.argv[1])
historic=Path(sys.argv[2]) if len(sys.argv)>2 else None
def read(p):
 if not p.exists():return []
 op=gzip.open if p.suffix=='.gz' else open
 with op(p,'rt')as f:
  rows=[]
  for line in f:
   try:rows.append(json.loads(line))
   except json.JSONDecodeError:pass # partial last write is never eligible for a restored panel
  return rows
def stats(rows):
 return {f:{'exact':sum(r['exact_eos'] for r in rows if r['family']==f),
 'heldout':sum(r['exact_eos'] and r['split']=='heldout' for r in rows if r['family']==f),
 'available':sum(bool(r['full_rank'][0]['eventful']) for r in rows if r['family']==f),
 'all_decisions_eventful':sum(r['eventless_decisions']==0 for r in rows if r['family']==f),
 'per_color':{col:sum(r['exact_eos'] and r['case_id'].endswith('-'+col) for r in rows if r['family']==f)for col in sorted({r['case_id'].rsplit('-',1)[-1] for r in rows if r['family']==f})},
 'rows':[{k:r[k]for k in ('case_id','decision_ids','exact_eos','learned_eos','eventless_decisions','observed_receipt_sha256')}|{'onset_available':r['full_rank'][0]['eventful'],'onset_margin':r['full_rank'][0]['margin']} for r in rows if r['family']==f]}for f in ('A','B')}
def panels(n):
 pending=collections.defaultdict(list);valid={};restores={}
 for x in n:
  if x['stage']=='free':pending[x['arm'],x['label']].append(x['row'])
  elif x['stage']=='restore':
   key=x['arm'],x['label']; rr=pending.pop(key)
   assert x['exact'] and len(rr)==x['n']==16 and len({r['case_id']for r in rr})==16
   assert all(d['full_vocabulary_count']==50257 for r in rr for d in r['full_rank'])
   valid[key]=rr;restores[key]=x
 return valid,restores,sum(map(len,pending.values()))
def events_compare(base,alt):
 assert [x['case_id']for x in base]==[x['case_id']for x in alt]
 return {'raw_equal':sum(x==y for x,y in zip(base,alt)), 'changed':[{'case':x['case_id'],'before':x['decision_ids'],'after':y['decision_ids'],'exact_before':x['exact_eos'],'exact_after':y['exact_eos'],'available_before':x['full_rank'][0]['eventful'],'available_after':y['full_rank'][0]['eventful']}for x,y in zip(base,alt)if x['decision_ids']!=y['decision_ids'] or x['full_rank'][0]['eventful']!=y['full_rank'][0]['eventful']]}
def audit(tag):
 n=read(root/(tag+'-native.jsonl'));c=read(root/(tag+'-credit.jsonl'))
 if not n:return {'status':'no native receipts'}
 assert n[0]['runtime']=='c91c016ec8b575663ba53bac8a9e4cf8255dbcddfa8ef65fb87a01170051691a'
 v,r,partial=panels(n);tr=[x for x in n if x['stage']=='train'];gate=next((x for x in n if x['stage']=='A_gate'),None)
 gfile=root/(tag+'.guard')
 result={'status':n[-1].get('status')if n[-1]['stage']=='summary'else 'partial','seed':n[0]['seed'],'panel':n[0]['panel'],'guard':gfile.read_text()if gfile.exists()else '', 'gate':gate,'free':sum(map(len,v.values())), 'partial_free':partial, 'eval_ticks':sum(x['physical_ticks'] for rows in v.values()for x in rows), 'train_ticks':sum(x['ticks']for x in tr),'updates':sum(y['updated']for x in tr for y in x['credits']), 'restored_panels':len(v),'panels':{a+'/'+b:stats(rows)for (a,b),rows in v.items()},'phase_pairs':[], 'route_pairs':[]}
 if gate:
  for x in n:
   if x['stage']=='same_owner_gate':
    assert x['owner']==gate['owner'] and x['owner_exact'] and x['exact_raw']==16 and v[x['arm'],'preB_repeat']==v['control','after_A360']
   if x['stage']=='arm_restore':assert x['exact'] and x['owner']==gate['owner']
 for x in n:
  if x['stage']=='phase_pair':
   a,b,d=x['train_arm'],x['read_arm'],x['dose'];k1=(a,f'after_B{d}');k2=(b,f'phase_train_{a}_read_{b}_B{d}')
   assert x['exact']and r[k1]['owner']==r[k2]['owner']==x['owner']
   p1,p2=stats(v[k1]),stats(v[k2])
   assert [p1['A']['exact'],p1['B']['exact'],p2['A']['exact'],p2['B']['exact']]==[x['stock_A'],x['stock_B'],x['alt_A'],x['alt_B']]
   result['phase_pairs'].append(x|events_compare(v[k1],v[k2]))
  if x['stage']=='route_panel':
   k1=('bank-separate','after_B360');k2=('bank-separate','route_'+x['mode'])
   assert r[k1]['owner']==r[k2]['owner']==x['owner']
   result['route_pairs'].append(x|events_compare(v[k1],v[k2]))
 for stage in ('cue_receipt','source_receipt'):
  rr=[x for x in c if x['stage']==stage]
  result[stage]={'total':len(rr),'unqualified':sum(not x['qualified']for x in rr)}
 # Each proposal/source receipt has first-token label and subsequent positions use None; attach to the latest first-token panel.
 proposed=collections.defaultdict(list);cur=None
 for x in c:
  if x['stage']!='actual_proposal':continue
  assert x['actual_readout_count']==len(x['selected']) and x['actual_output_vocab']==50257
  if x['omitted']:assert x['actual_tdr_count']==0 and x['actual_tdr_norm']==0.
  if x['training']:key=(x['arm'],'train',x['wave'])
  else:
   if x['case'] is not None:cur=(x['arm'],x['case'][0])
   assert cur is not None
   key=cur
  proposed[key].append(x)
 result['actual_proposals']={}
 for k,rr in proposed.items():
  expected=sum(len(x['distributions'])for x in v[k])if k in v else (24 if len(k)==3 else None)
  result['actual_proposals']['/'.join(map(str,k))]={'count':len(rr),'expected':expected,'all_match':expected==len(rr),'omitted':sum(x['omitted']for x in rr),'zero':sum(x['actual_tdr_norm']==0. for x in rr),'selected_counts':sorted({x['actual_readout_count']for x in rr})}
 route=collections.defaultdict(list);actual=collections.defaultdict(list)
 for x in c:
  if x['stage']=='route_cue':
   assert x['omitted']==(x['mode']!='anchor' and x['conflict'])
   if x['omitted']:assert x['actual_norm']==0.
   else:assert x['actual_sha']==x['before_sha']
   route[x['mode']].append(x)
  if x['stage']=='route_cue_actual':
   assert x['actual_vocab']==50257
   if x['mode']!='anchor'and x['conflict']:assert x['tdr_norm']==0.
   actual[x['mode']].append(x)
 result['route_cue']={m:{'calls':len(rr),'actual_calls':len(actual[m]),'eligible_conflict':sum(x['conflict']for x in rr),'omitted':sum(x['omitted']for x in rr),'changed':sum(x['actual_sha']!=x['before_sha']for x in rr),'selected_counts':sorted({len(x['selected'])for x in rr}),'mode_matches':all(a['tdr_norm']==b['actual_norm'] and a['actual_candidates']==len(b['selected'])for a,b in zip(actual[m],rr))}for m,rr in route.items()}
 result['bank_anchor']={m:{'calls':len(rr),'eligible':sum(x['eligible']for x in rr),'conflicts':sum(x['conflict']for x in rr),'changed':sum(x['stock_sha']!=x['actual_sha']for x in rr)}for m in route for rr in [[x for x in c if x['stage']=='bank_anchor'and x['mode']==m]]}
 if historic and tag in ('1883','1885','anchor'):
  old=historic/('anchor/results/anchor-native.jsonl.gz'if tag=='anchor'else f'cue/consistent-{tag}/{tag}-native.jsonl.gz')
  if old.exists():
   hv,_,_=panels(read(old));result['historical_raw_parity']={a+'/'+b:sum(x==y for x,y in zip(rows,hv[a,b]))for (a,b),rows in v.items()if (a,b) in hv}
 return result
res={tag:audit(tag)for tag in ('1883','1885','anchor','1901')}
print(json.dumps(res,indent=2,allow_nan=False))
