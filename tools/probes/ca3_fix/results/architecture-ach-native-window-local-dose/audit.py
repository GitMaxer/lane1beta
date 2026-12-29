import json,sys,collections,gzip
from pathlib import Path
W=Path(sys.argv[1]);out={}
for s in (2237,2239):
 tag=f'{s}-color';n=list(map(json.loads,open(W/f'{tag}-main.jsonl')));assert n[-1]['status']=='complete';tr=[z for z in n if z['stage']=='train'];assert len(tr)==8
 rows=[z for z in n if z['stage']=='free'];assert len(rows)==128 and sum(z['stage']=='state_restore'and z['exact']for z in n)==8
 panels={m:{z['case']:z for z in rows if z['window_mode']==m}for m in ('stock','local','uniform','global')};assert all(len(p)==32 and set(p)==set(panels['stock'])for p in panels.values())
 def stat(rr):
  g=collections.defaultdict(list)
  for z in rr:g[z['row']['pair']].append(z);assert z['row']['full_rank'][0]['full_vocabulary_count']==50257
  return {'available':sum(z['row']['full_rank'][0]['eventful']for z in rr),'exact':sum(z['row']['exact_eos']for z in rr),'both':sum(all(z['row']['exact_eos']for z in v)for v in g.values()),'heldout_both':sum(v[0]['row']['split']=='heldout' and all(z['row']['exact_eos']for z in v)for v in g.values())}
 def peak(z):
  g=collections.defaultdict(int)
  for t in z['neural']:g[t['clock']]+=t['spikes']
  return max(g.values(),default=0)
 outm={}
 for m,p in panels.items():
  rr=list(p.values());assert all(len(z['actions'])<=1 for z in rr)
  act=[z for z in rr if z['actions']];untouched=[z for z in rr if not z['actions']];base=panels['stock']
  route_receipts=[]
  for z in act:
   a=z['actions'][0];prior=[t for t in z['neural']if t['clock']<=a['clock']];later=[t for t in z['neural']if t['clock']>a['clock']];assert prior and later
   route_receipts.append({'case':z['case'],'clock':a['clock'],'previous_best':a['best'],'prior_zones':sorted({t['zone']for t in prior}),'continuation_zones':sorted({t['zone']for t in later}),'best_visited_in_continuation':any(t['zone']==a['best']for t in later)})
  outm[m]={'previous_zone_route_receipts':route_receipts,'previous_best_visited_next_window':sum(z['best_visited_in_continuation']for z in route_receipts),'metrics':stat(rr),'triggered':len(act),'dose_receipts':[x['actions'][0]for x in act],'triggered_native_event':sum(z['row']['full_rank'][0]['eventful']for z in act),'triggered_exact':sum(z['row']['exact_eos']for z in act),'triggered_pyr_peak_pairs':[{'case':z['case'],'stock_peak':peak(base[z['case']]),'actual_peak':peak(z)}for z in act],'stock_eventful_to_missing':sum(base[k]['row']['full_rank'][0]['eventful'] and not v['row']['full_rank'][0]['eventful']for k,v in p.items()),'stock_exact_to_wrong':sum(base[k]['row']['exact_eos'] and not v['row']['exact_eos']for k,v in p.items()),'untouched_raw_exact':sum(z['row']==base[z['case']]['row']for z in untouched),'untouched_count':len(untouched)}
 hist=list(map(json.loads,gzip.open(Path(__file__).parent.parent/'architecture-ach-type-physiology'/f'{tag}-results'/f'{tag}-main.jsonl.gz','rt')));h=[z for z in hist if z['stage']=='free'and z['label']=='after_training'];fields=('decision_ids','full_rank','physical_ticks','exact_eos','finish_reason')
 historical=sum(z['case']in panels['stock'] and all(z['row'][k]==panels['stock'][z['case']]['row'][k] for k in fields)for z in h)
 out[tag]={'historical_stock_raw_equal':historical,'historical_n':len(h),'free':128,'eval_ticks':sum(z['row']['physical_ticks']for z in rows),'train_ticks':sum(z['ticks']for z in tr),'updates':sum(z['updates']for z in tr),'panels':outm,'guard':(W/f'{tag}-guard.log').read_text()}
print(json.dumps(out,indent=2))
