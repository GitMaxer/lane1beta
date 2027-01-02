import json,sys,collections,gzip
from pathlib import Path
W=Path(sys.argv[1]);root=Path(__file__).parent.parent/'architecture-chronological-aggregation'
a={}
for seed in (2203,2213):
 hist=json.load(open(root/'summary.json'))[f'{seed}-stock']
 for arm in ('chrono_sum','chrono_bind','swap_bind'):
  tag=f'{seed}-{arm}';n=[json.loads(l)for l in open(W/f'{tag}-main.jsonl')];assert n[-1]['status']=='complete'
  assert n[0]['runtime']=='c91c016ec8b575663ba53bac8a9e4cf8255dbcddfa8ef65fb87a01170051691a'
  assert n[0]['cases']==hist['start']['cases'] and n[0]['owner']==hist['start']['owner']
  tr=[z for z in n if z['stage']=='train'];assert [z['actual_schedule']for z in tr]==hist['schedule']
  assert all(len(z['credits'])==24 for z in tr)
  observer_qualified=all(len(z['actual_train_select'])==12 and len(z['actual_train_aggregation'])==12 for z in tr);assert observer_qualified
  support=[sum(bool(q.get('dedup')and q['dedup']['supported'])for q in z['actual_train_select'])for z in tr]
  panels={}
  for label in ('initial','after_A360'):
   rows=[z['row']for z in n if z['stage']=='free'and z['label']==label];assert len(rows)==16
   g=collections.defaultdict(list)
   for z in rows:g[z['pair']].append(z);assert z['full_rank'][0]['full_vocabulary_count']==50257
   panels[label]={'exact':sum(z['exact_eos']for z in rows),'heldout':sum(z['exact_eos']and z['split']=='heldout'for z in rows),'available':sum(z['full_rank'][0]['eventful']for z in rows),'both_exact':sum(all(z['exact_eos']for z in rr)for rr in g.values()),'heldout_both':sum(all(z['exact_eos']for z in rr)and rr[0]['split']=='heldout'for rr in g.values()),'support':sum(bool(z['prep'][0]['dedup']and z['prep'][0]['dedup']['supported'])for z in rows),'receipts':[z['prep'][0]['dedup']for z in rows]}
  assert sum(z['stage']=='restore'and z['exact']for z in n)==2
  prior_path=root.parent/'architecture-chronological-online'/f'{tag}-results'/f'{tag}-main.jsonl.gz'
  pr=[json.loads(l)for l in gzip.open(prior_path,'rt')]
  parity={}
  for label in ('initial','after_A360'):
   aa=[z['row']for z in n if z['stage']=='free'and z['label']==label];bb=[z['row']for z in pr if z['stage']=='free'and z['label']==label]
   assert len(aa)==len(bb)==16 and [z['case_id']for z in aa]==[z['case_id']for z in bb]
   parity[label]={f:sum(x[f]==y[f]for x,y in zip(aa,bb))for f in ('decision_ids','full_rank','physical_ticks','exact_eos','finish_reason')}
  train_parity=[{'wave':a['wave'],'ticks':a['ticks']==b['ticks'],'W_exact':a['after']['W']==b['after']['W'],'credits_exact':a['credits']==b['credits']}for a,b in zip(tr,[z for z in pr if z['stage']=='train'])]

  a[tag]={'status':n[-1]['status'],'free':32,'eval_ticks':sum(z['row']['physical_ticks']for z in n if z['stage']=='free'),'train_ticks':sum(z['ticks']for z in tr),'updates':sum(y['updated']for z in tr for y in z['credits']),'historical_raw_parity':parity,'historical_train_parity':train_parity,'actual_train_support':support,'train_observer_qualified':observer_qualified,'actual_train_select':[z['actual_train_select']for z in tr],'actual_train_aggregation':[z['actual_train_aggregation']for z in tr],'panels':panels,'guard':(W/f'{tag}-guard.log').read_text()}
print(json.dumps(a,indent=2))
