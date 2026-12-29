import gzip,json,sys,collections
from pathlib import Path
W=Path(sys.argv[1]);root=Path(__file__).parent.parent/'architecture-chronological-aggregation'
def group(n):
 pending=collections.defaultdict(list);valid={}
 for x in n:
  if x['stage']=='free':pending[x['label']].append(x['row'])
  if x['stage']=='restore':
   rr=pending.pop(x['label']);assert x['exact'] and len(rr)==x['n']==16 and all(z['full_rank'][0]['full_vocabulary_count']==50257 for z in rr)
   valid[x['label']]=rr
 return valid
out={}
for seed in (2203,2213):
 tag=f'{seed}-stock';n=[json.loads(l)for l in open(W/f'{tag}-main.jsonl')];v=group(n)
 hist=group([json.loads(l)for l in gzip.open(root/f'{tag}-results'/f'{tag}-main.jsonl.gz','rt')])
 assert all(all(a[k]==b[k]for k in ('decision_ids','full_rank','physical_ticks','exact_eos','finish_reason'))for label in ('initial','after_A360')for a,b in zip(v[label],hist[label]))
 panels={}
 for label,rows in v.items():
  g=collections.defaultdict(list)
  for z in rows:g[z['pair']].append(z)
  panels[label]={'exact':sum(z['exact_eos']for z in rows),'heldout':sum(z['exact_eos']and z['split']=='heldout'for z in rows),'available':sum(z['full_rank'][0]['eventful']for z in rows),'both_exact':sum(all(z['exact_eos']for z in rr)for rr in g.values()),'heldout_both':sum(all(z['exact_eos']for z in rr)and rr[0]['split']=='heldout'for rr in g.values()),'support':sum(bool(z['prep'][0]['dedup'] and z['prep'][0]['dedup']['supported'])for z in rows),'receipts':[z['prep'][0]['dedup']for z in rows]}
 tr=[z for z in n if z['stage']=='train']
 out[tag]={'status':n[-1]['status'],'guard':(W/f'{tag}-guard.log').read_text(),'free':sum(map(len,v.values())),'eval_ticks':sum(z['physical_ticks']for rr in v.values()for z in rr),'train_ticks':sum(z['ticks']for z in tr),'updates':sum(y['updated']for z in tr for y in z['credits']),'panels':panels}
print(json.dumps(out,indent=2,allow_nan=False))
