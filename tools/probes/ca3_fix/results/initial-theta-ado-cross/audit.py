"""Audit actual native initial access, no model simulation or reconstruction."""
import collections,gzip,json,sys,statistics
from pathlib import Path
root=Path(sys.argv[1])
historic=Path(__file__).resolve().parent.parent/'initial-physiology-access'
tags=('1913-balanced','1913-mirrored','1907-balanced')
def read(p):
 op=gzip.open if p.suffix=='.gz' else open
 with op(p,'rt')as f:return [json.loads(x)for x in f]
def panels(receipts):
 pending=collections.defaultdict(list);valid={};restores={}
 for x in receipts:
  if x['stage']=='free':pending[x['label']].append(x['row'])
  elif x['stage']=='restore':
   key=x['label'];rr=pending.pop(key)
   assert x['exact'] and len(rr)==x['n'] and len({r['case_id']for r in rr})==len(rr)
   assert all(d['full_vocabulary_count']==50257 for r in rr for d in r['full_rank'])
   valid[key]=rr;restores[key]=x
 return valid,restores,sum(map(len,pending.values()))
def means(vals):
 return statistics.mean(vals)if vals else None
def m(rows):
 a=[r for r in rows if r['family']=='A']
 res={'A_exact':sum(x['exact_eos']for x in a),'heldout':sum(x['exact_eos'] and x['split']=='heldout'for x in a),'available':sum(bool(x['full_rank'][0]['eventful'])for x in a),'rows':[]}
 for r in a:
  n=r.get('neural',[]); 
  res['rows'].append({'case':r['case_id'],'output':r['decision_ids'],'exact':r['exact_eos'],'available':r['full_rank'][0]['eventful'],
   'margin':r['full_rank'][0]['margin'],'neural_steps':len(n),'pyr_spikes':sum(y['spikes']for y in n),
   'max_pyr_voltage_margin':max((y['max_voltage_margin']for y in n),default=None),
   'zones':{str(z):{'pyr_spikes':sum(y['spikes']for y in n if y['zone']==z),'max_voltage_margin':max((y['max_voltage_margin']for y in n if y['zone']==z),default=None),'mean_calcium':means([y['pre']['ca'][0]for y in n if y['zone']==z]),'mean_ado_i':means([y['pre']['ado_i'][0]for y in n if y['zone']==z]),'mean_zone_ado':means([y['zone_ado']for y in n if y['zone']==z])}for z in range(4)}})
 return res
def one(tag):
 n=read(root/(tag+'-main.jsonl'));c=read(root/(tag+'-credit.jsonl'))
 v,r,partial=panels(n);h,hr,_=panels(read(historic/(tag+'-results')/(tag+'-main.jsonl.gz')))
 assert n[0]['runtime']=='c91c016ec8b575663ba53bac8a9e4cf8255dbcddfa8ef65fb87a01170051691a'
 tr=[x for x in n if x['stage']=='train'];cc=[x for x in c if x['stage']=='learn']
 for t in tr:
  assert t['family']=='A' and t['ticks']==120 and len(t['actual_schedule'])==12
  w=[x for x in cc if x['wave']==t['wave']]
  assert len(w)==len(t['credits'])==24
  assert all(x['target']==y['target']and x['updated']==y['updated']and x['frames']==y['frames']for x,y in zip(w,t['credits']))
 parity={}
 for lab,rows in v.items():
  if lab not in h:continue
  old={x['case_id']:x for x in h[lab]}
  parity[lab]={'raw_equal':sum(x==old[x['case_id']]for x in rows),'n':len(rows),'owner_equal':r[lab]['owner']==hr[lab]['owner']}
 receipts={x['mode']:x for x in n if x['stage']=='intervention'}
 anchor=next((x for x in n if x['stage']=='physiology_anchor'),None)
 for mode,x in receipts.items():
  expected=anchor['theta_quiet'] if mode in ('quiet2','stock-quiet-theta','theta-ado75') else anchor['theta_stock']
  assert x['theta_hashes']==expected
  assert x['ticks']==(2 if mode in ('quiet2','quiet-stock-theta') else 0)
  assert x['qualified'] and x['after']['clock']-x['before']['clock']==x['ticks']
  if mode in ('ado75','theta-ado75','ado50'):
   factor=.5 if mode=='ado50' else .75
   assert all(abs(a-b*factor)<1e-8 for a,b in zip(x['phys']['zone_ado'],anchor['phys']['zone_ado']))
 for x in n:
  if x['stage']!='intervention_restore':continue
  assert x['exact'] and anchor and x['owner']==anchor['owner']
  mode=x['mode']
  if receipts[mode]['qualified']:
   assert receipts[mode]['durable']==anchor['durable']
   assert r['phys_'+mode]['owner']==receipts[mode]['after']
 sources={stage:{'total':sum(x['stage']==stage for x in c),'unqualified':sum(x['stage']==stage and not x['qualified']for x in c)}for stage in ('cue_receipt','source_receipt')}
 return {'status':n[-1].get('status')if n[-1]['stage']=='summary'else 'partial','guard':(root/(tag+'-guard.log')).read_text(),'free':sum(map(len,v.values())),'partial':partial,'eval_ticks':sum(x['physical_ticks'] for rows in v.values()for x in rows),'train_ticks':sum(x['ticks']for x in tr),'updates':sum(y['updated']for x in tr for y in x['credits']),'parity':parity,'panels':{lab:m(rows)for lab,rows in v.items()},'anchor':anchor,'interventions':receipts,'intervention_restores':sum(x['stage']=='intervention_restore'for x in n),'sources':sources}
print(json.dumps({tag:one(tag)for tag in tags},indent=2,allow_nan=False))
