import gzip,json,collections,statistics
from pathlib import Path
p=Path(__file__).parent;n=list(map(json.loads,gzip.open(p/'2239-color-main.jsonl.gz','rt')));assert n[-1]['status']=='complete' and sum(z['stage']=='state_restore'and z['exact']for z in n)==8
rr=[z for z in n if z['stage']=='free'];assert len(rr)==128;base={z['case']:z for z in rr if z['window_mode']=='stock'};out={}
for m in ('stock','local','uniform','global'):
 q=[z for z in rr if z['window_mode']==m];assert len(q)==32 and {z['case']for z in q}==set(base)
 g=collections.defaultdict(list);acts=[]
 for z in q:
  r=z['row'];g[r['pair']].append(z);assert r['full_rank'][0]['full_vocabulary_count']==50257 and len(z['actions'])<=1
  if z['actions']:
   a=z['actions'][0];prior=[t for t in z['neural']if t['clock']<=a['clock']];later=[t for t in z['neural']if t['clock']>a['clock']];assert prior and later
   acts.append({'case':z['case'],'clock':a['clock'],'previous_best':a['best'],'prior_zones':sorted({t['zone']for t in prior}),'continuation_zones':sorted({t['zone']for t in later}),'best_visited_in_continuation':any(t['zone']==a['best']for t in later),'available':r['full_rank'][0]['eventful'],'exact':r['exact_eos'],'dose':a['drop']})
 out[m]={'available':sum(z['row']['full_rank'][0]['eventful']for z in q),'exact':sum(z['row']['exact_eos']for z in q),'both':sum(all(z['row']['exact_eos']for z in v)for v in g.values()),'triggered':len(acts),'triggered_available':sum(z['available']for z in acts),'triggered_exact':sum(z['exact']for z in acts),'best_visited_next_window':sum(z['best_visited_in_continuation']for z in acts),'stock_exact_lost':sum(base[z['case']]['row']['exact_eos']and not z['row']['exact_eos']for z in q),'untouched_raw_exact':sum(z['row']==base[z['case']]['row']for z in q if not z['actions']),'actions':acts}
# actual route split, not merely requested intervention
h=list(map(json.loads,gzip.open(p.parent/'architecture-ach-type-physiology/2239-color-results/2239-color-main.jsonl.gz','rt')));prior=[z for z in h if z['stage']=='free'and z['label']=='after_training'];fields=('decision_ids','full_rank','physical_ticks','exact_eos','finish_reason');parity=sum(z['case']in base and all(z['row'][k]==base[z['case']]['row'][k] for k in fields)for z in prior)
print(json.dumps({'count_excluded':True,'panels':out,'historical_raw_stock_equal':parity,'historical_n':len(prior),'actual_terminal':True},indent=2))
