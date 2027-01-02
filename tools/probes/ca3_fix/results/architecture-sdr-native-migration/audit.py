import gzip,json,sys,collections
from pathlib import Path
W=Path(sys.argv[1]);root=Path(__file__).parent.parent/'architecture-sdr-fourway'
def group(n):
 pending=collections.defaultdict(list);valid={}
 for x in n:
  if x['stage']=='free':pending[x['label']].append(x['row'])
  if x['stage']=='restore':
   rr=pending.pop(x['label']);assert x['exact'] and len(rr)==x['n']==16 and all(z['full_rank'][0]['full_vocabulary_count']==50257 for z in rr)
   valid[x['label']]=rr
 return valid
out={}
for seed in (2099,2111):
 tag=f'{seed}-stock';n=[json.loads(l)for l in open(W/f'{tag}-main.jsonl')];v=group(n)
 hist={}
 for arm in ('stock','mixed'):
  t=f'{seed}-{arm}';hist[arm]=group([json.loads(l)for l in gzip.open(root/f'{t}-results'/f'{t}-main.jsonl.gz','rt')])
 p={}
 for label,arm,ref in [('initial','stock','initial'),('after_A720','stock','after_A720'),('after_A720_migrated','mixed','after_A720')]:
  a,b=v[label],hist[arm][ref];assert [z['case_id']for z in a]==[z['case_id']for z in b]
  parity={k:sum(r[k]==q[k]for r,q in zip(a,b))for k in ('decision_ids','full_rank','physical_ticks','exact_eos','finish_reason')}
  if arm=='stock':assert all(z==16 for z in parity.values())
  p[label]={'parity':parity,'exact':sum(z['exact_eos']for z in a),'heldout':sum(z['exact_eos']and z['split']=='heldout'for z in a),'available':sum(z['full_rank'][0]['eventful']for z in a)}
 migrate=next(z for z in n if z['stage']=='migration');restore=next(z for z in n if z['stage']=='migration_restore');assert restore['exact']and restore['owner']==migrate['before']and migrate['all72']
 tr=[z for z in n if z['stage']=='train']
 out[tag]={'status':n[-1]['status'],'guard':(W/f'{tag}-guard.log').read_text(),'free':sum(map(len,v.values())),'eval_ticks':sum(z['physical_ticks']for rr in v.values()for z in rr),'train_ticks':sum(z['ticks']for z in tr),'updates':sum(y['updated']for z in tr for y in z['credits']),'panels':p,'migration':migrate}
print(json.dumps(out,indent=2,allow_nan=False))
