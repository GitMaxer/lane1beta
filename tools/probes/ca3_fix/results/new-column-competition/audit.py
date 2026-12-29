"""Audit native free/teacher receipts, strict quiet2 gate and matched B evaluation."""
import collections,gzip,json,sys,statistics
from pathlib import Path
root=Path(sys.argv[1])
tags=tuple(f'{s}-balanced' for s in (1913,1921))
def read(p):
 rows=[]
 for line in p.read_text().splitlines():
  try:rows.append(json.loads(line))
  except json.JSONDecodeError:pass
 return rows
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
def m(rows,f):
 a=[r for r in rows if r['family']==f]
 out=[]
 for r in a:
  n=r.get('neural',[]);d=r['distributions'][0]
  out.append({'case':r['case_id'],'output':r['decision_ids'],'exact':r['exact_eos'],'available':r['full_rank'][0]['eventful'],'rank':r['full_rank'][0]['rank'],'margin':r['full_rank'][0]['margin'],'neural_steps':len(n),'pyr_spikes':sum(y['spikes']for y in n),'max_margin':max((y['max_voltage_margin']for y in n),default=None),'first_post_zone_atp':d['zone_atp'],'first_post_zone_ado':d['zone_ado'],'first_post_zone_load':d['zone_load']})
 return {'n':len(a),'exact':sum(x['exact_eos']for x in a),'heldout':sum(x['exact_eos']and x['split']=='heldout'for x in a),'available':sum(bool(x['full_rank'][0]['eventful'])for x in a),'rows':out,'pyr_spikes':sum(r['pyr_spikes']for r in out),'neural_steps':sum(r['neural_steps']for r in out),'mean_first_post_atp':statistics.mean(z for r in out for z in r['first_post_zone_atp'])if out else None}
def one(tag):
 n=read(root/(tag+'-main.jsonl'));c=read(root/(tag+'-credit.jsonl'))
 if not n:return {'status':'no receipts','guard':(root/(tag+'-guard.log')).read_text()}
 v,r,partial=panels(n);tr=[x for x in n if x['stage']=='train'];cc=[x for x in c if x['stage']=='learn']
 assert n[0]['runtime']=='c91c016ec8b575663ba53bac8a9e4cf8255dbcddfa8ef65fb87a01170051691a'
 for t in tr:
  assert t['family']==('A'if t['wave']<=3 else 'B') and t['ticks']==120 and len(t['actual_schedule'])==12
  w=[x for x in cc if x['wave']==t['wave']]
  assert len(w)==len(t['credits'])==24
  assert all(x['target']==y['target']and x['updated']==y['updated']and x['frames']==y['frames']for x,y in zip(w,t['credits']))
 ints={x['label']:x for x in n if x['stage']=='intervention'}
 for x in n:
  if x['stage']!='intervention_restore':continue
  iv=ints[x['label']]
  assert x['exact'] and x['owner']==iv['before']
  if iv['qualified']:
   assert iv['durable_after']==iv['durable_before'] and iv['after']['clock']-iv['before']['clock']==iv['ticks']
   assert r[x['label']]['owner']==iv['after']
 qualified_policies={};policy_rows={}
 for x in n:
  if x['stage']!='conditional':continue
  lab=x['label'];stock=v[x['stock_label']];retry=v.get(x['retry_label'],[])
  need=[row['case_id'] for row in stock if row['finish_reason']=='no_mesh_event' and not row['full_rank'][0]['eventful'] and not row['decision_ids']]
  assert len(stock)==x['stock_n'] and need==x['retry_ids']==[row['case_id']for row in retry]
  assert x['owner']==r[x['stock_label']]['owner']
  if need:
   iv=ints[x['retry_label']]
   assert iv['before']==x['owner'] and iv['qualified'] and iv['ticks']==2
  rr={row['case_id']:row for row in retry}
  chosen=[rr.get(row['case_id'],row) for row in stock]
  assert x['stock_ticks']==sum(row['physical_ticks'] for row in stock)
  assert x['extra_ticks']==sum(row['physical_ticks'] for row in retry)+2*len(retry)
  assert len(x['selected'])==len(chosen)
  for sel,row in zip(x['selected'],chosen):
   assert sel['case']==row['case_id'] and sel['receipt']==row['observed_receipt_sha256'] and sel['eventful']==row['full_rank'][0]['eventful'] and sel['exact']==row['exact_eos']
   assert sel['from']==('retry' if row['case_id']in rr else 'stock')
  assert x['stock_eventful_kept']==sum(bool(row['full_rank'][0]['eventful']) for row in stock)
  assert x['retry_eventful']==sum(bool(row['full_rank'][0]['eventful'])for row in retry)
  policy_rows[lab]=chosen
  qualified_policies[lab]={'retry_ids':need,'retry_eventful':x['retry_eventful'],'retry_exact':sum(row['exact_eos']for row in retry),'extra_ticks':x['extra_ticks'],'stock_ticks':x['stock_ticks'],'metrics':{f:m(chosen,f)for f in ('A','B')}}
 gate=next((x for x in n if x['stage']=='A_gate'),None)
 if gate:
  pre=policy_rows.get('initial_conditional',[]);post=policy_rows.get('after_A360_conditional',[])
  assert gate['passed']==(len(pre)==16 and len(post)==16 and m(post,'A')['exact']==8 and bool({x['case_id']for x in post if x['family']=='A' and x['split']=='heldout' and x['exact_eos']}-{x['case_id']for x in pre if x['family']=='A' and x['split']=='heldout' and x['exact_eos']}))
  assert gate['passed'] or all(t['family']=='A'for t in tr)
  if any(t['family']=='B' for t in tr):
   assert gate['passed'] and v['preB_repeat']==v['after_A360'] and r['preB_repeat']['owner']==gate['owner']
 whist=Path(__file__).resolve().parent.parent/'old-new-stop-cross'/f'{tag}-results'/f'{tag}-main.jsonl.gz'
 with gzip.open(whist,'rt')as f:hist=[json.loads(line)for line in f]
 hp,hr,_=panels(hist)
 parity={}
 for lab,rows in v.items():
  if lab in hp:
   prior={x['case_id']:x for x in hp[lab]}
   parity[lab]={'n':len(rows),'exact':sum(all(row[k]==prior[row['case_id']][k]for k in ('decision_ids','finish_reason','exact_eos','full_rank','physical_ticks'))for row in rows)}
 wr={x['label']:x for x in n if x['stage']=='W_intervention'}
 wresults={}
 for restored in n:
  if restored['stage']!='W_restore':continue
  lab=restored['label'];iv=wr[lab]
  assert restored['exact'] and restored['owner']==iv['before'] and iv['qualified']
  assert iv['before']['clock']==iv['after']['clock'] and iv['durable_after']['W']==iv['after']['W']
  assert {k:z for k,z in iv['durable_before'].items()if k!='W'}=={k:z for k,z in iv['durable_after'].items()if k!='W'}
  stock_lab=lab.split('_W_')[0]
  assert r[stock_lab]['owner']==iv['before'] and r[lab]['owner']==iv['after']
  rows=v[lab];sr=v[stock_lab];cr=[x for x in n if x['stage']=='W_cross'and x['label']==lab]
  assert len(cr)==len(rows)==len(sr)==16
  for x,y,z in zip(sr,rows,cr):
   assert x['case_id']==y['case_id']==z['case']
   assert z['read_exact']==(x['distributions'][0]['read']['sha']==y['distributions'][0]['read']['sha'])
   if z['qualified']:
    assert z['stock_physical']['score_sha']==x['distributions'][0]['score_sha'] and z['alternative_physical']['score_sha']==y['distributions'][0]['score_sha']
    assert z['stock_physical']['winner']==x['decision_ids'][0] and z['alternative_physical']['winner']==y['decision_ids'][0]
    if z['read_exact']:assert z['detached_stock_read_alt_W']==z['alternative_physical'] and z['detached_alt_read_stock_W']==z['stock_physical']
  wresults[lab]={'receipt':iv,'n':len(cr),'qualified':sum(z['qualified']for z in cr),'read_exact':sum(z['read_exact']for z in cr),'cross':cr}
 sweep=[z for z in n if z['stage']=='detached_sweep']
 sweep_summary=[]
 if sweep:
  assert [z['fraction'] for z in sweep]==[i/20 for i in range(len(sweep))]
  sr=v['after_B360']
  for z in sweep:
   assert len(z['rows'])==16
   for x,y in zip(sr,z['rows']):
    assert x['case_id']==y['case'] and int(x['target'])==y['target']
   sweep_summary.append({'fraction':z['fraction'],'qualified':sum(y['qualified'] for y in z['rows']),
       **{f:sum(y['qualified'] and y['detached']['winner']==y['target'] and x['family']==f for x,y in zip(sr,z['rows'])) for f in ('A','B')},
       'rows':z['rows']})
  for lab,mode in [('after_B360_W_all-five',0),('after_B360_W_blend25',.25),('after_B360_W_blend50',.5),('after_B360_W_blend75',.75)]:
   if lab not in wresults:continue
   row=next(z for z in sweep if z['fraction']==mode)
   for x,y in zip(row['rows'],wresults[lab]['cross']):
    if x['qualified'] and y['qualified'] and y['read_exact']:
     assert x['detached']==y['alternative_physical']
 hist_full=hp.get('after_B360_W_full',[])
 same_five=v.get('after_B360_W_all-five',[])
 full_five=None
 if hist_full and same_five:
  prior={r['case_id']:r for r in hist_full}
  assert set(prior)=={r['case_id']for r in same_five}
  full_five={'n':len(same_five),'same_decision_finish':sum((prior[r['case_id']]['decision_ids'],prior[r['case_id']]['finish_reason'])==(r['decision_ids'],r['finish_reason']) for r in same_five)}
 sources={stage:{'total':sum(x['stage']==stage for x in c),'unqualified':sum(x['stage']==stage and not x['qualified']for x in c)}for stage in ('cue_receipt','source_receipt')}
 return {'status':n[-1].get('status')if n[-1]['stage']=='summary'else 'partial','guard':(root/(tag+'-guard.log')).read_text(),'free':sum(map(len,v.values())),'partial':partial,'eval_ticks':sum(x['physical_ticks'] for rows in v.values()for x in rows),'train_ticks':sum(x['ticks']for x in tr),'updates':sum(y['updated']for x in tr for y in x['credits']),'train_waves':[{'wave':t['wave'],'family':t['family'],'updates':sum(z['updated']for z in t['credits']),'schedule':t['actual_schedule']}for t in tr],'panels':{lab:{f:m(rows,f)for f in ('A','B')}for lab,rows in v.items()},'gate':gate,'W_crosses':wresults,'detached_sweep':sweep_summary,'historical_full_vs_five':full_five,'historical_parity':parity,'policies':qualified_policies,'interventions':ints,'intervention_restores':sum(x['stage']=='intervention_restore'for x in n),'sources':sources,'summary':n[-1] if n[-1]['stage']=='summary'else None}
print(json.dumps({tag:one(tag)for tag in tags},indent=2,allow_nan=False))
