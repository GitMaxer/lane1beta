"""Direct actual first-distribution pyr observer; unavailable is never treated as zero evidence."""
import collections,json,sys,statistics,gzip
from pathlib import Path
w=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).parent
out={}
for seed in (2237,2239):
 for arm in ('neutral','color'):
  tag=f'{seed}-{arm}';plain=w/f'{tag}-main.jsonl';packed=w/f'{tag}-results'/f'{tag}-main.jsonl.gz'
  with (plain.open() if plain.exists() else gzip.open(packed,'rt'))as f: n=list(map(json.loads,f))
  assert n[-1]['status']=='complete' and next(z for z in n if z['stage']=='historical_gate')['exact']==64
  base=[z for z in n if z['stage']=='free' and z['label']=='after_training'];assert len(base)==32
  b={z['case']:z for z in base};g=collections.defaultdict(list)
  for z in base:g[(z['ctx'],'stock')].append(z)
  for z in n:
   if z['stage']=='retry':g[(z['ctx'],z['mode'])].append(z)
  result={}
  for (ctx,mode),rr in g.items():
   qualified=[z for z in rr if z['neural']]
   quiet=[z for z in qualified if not any(t['spikes'] for t in z['neural'])]
   miss=[z for z in qualified if not z['row']['full_rank'][0]['eventful']]
   paired=[(b[z['case']],z)for z in qualified] if mode!='stock'else []
   pair_receipts=[]
   for a,c in paired:
    if not a['neural']:continue
    ac0=a['preps'][0] if a['preps']else {};ac1=c['preps'][0]if c['preps']else {}
    pair_receipts.append({'case':c['case'],'same_ach_at_prep':ac0.get('actual_ach_at_prep')==ac1.get('actual_ach_at_prep') and bool(ac0) and bool(ac1),'same_chosen_cue':ac0.get('chosen_sha')==ac1.get('chosen_sha') and bool(ac0) and bool(ac1),'pyr_stock':sum(t['spikes']for t in a['neural']),'pyr_retry':sum(t['spikes']for t in c['neural']),'max_margin_stock':max(t['margin']for t in a['neural']),'max_margin_retry':max(t['margin']for t in c['neural']),'available':c['row']['full_rank'][0]['eventful'],'exact':c['row']['exact_eos']})
   result[f'{ctx}-{mode}']={'rows':len(rr),'direct_pyr_qualified':len(qualified),'zero_spikes':len(quiet),'no_event_with_direct':len(miss),'zero_spikes_no_event':sum(z in quiet for z in miss),'eventful':sum(z['row']['full_rank'][0]['eventful']for z in rr),'exact':sum(z['row']['exact_eos']for z in rr),'median_peak_margin':statistics.median(max(t['margin']for t in z['neural'])for z in qualified)if qualified else None,'paired':pair_receipts}
  out[tag]=result
print(json.dumps(out,indent=2))
