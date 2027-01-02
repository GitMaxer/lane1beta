import json,sys,statistics
from pathlib import Path
d=json.loads(Path(sys.argv[1]).read_text())
out={'source':d['source'],'physical_ticks':d['physical_ticks'],'queries':len(d['queries']),'arms':{}}
for k in ('stock','anchor','pre','ordered'):
 by={}
 for top in ('5','8','16','24'):
  by[top]={}
  for variant in sorted({x['variant'] for x in d['queries']}):
   xs=[x for x in d['queries'] if x['variant']==variant]
   def count(f):return sum(bool(f(x,x['results'][k][top])) for x in xs)
   by[top][variant]=dict(n=len(xs),top1=count(lambda x,r:x['target'] is not None and r['returned'] and r['returned'][0]==x['target']),candidate=count(lambda x,r:x['target'] is not None and x['target'] in r['returned']),all_same=count(lambda x,r:r['all_same']),full_correct=count(lambda x,r:x['target'] is not None and r['full']==x['target']),count_correct=count(lambda x,r:x['target'] is not None and r['count']==x['target']),full_false=count(lambda x,r:r['full'] is not None and r['full']!=x['target']),count_false=count(lambda x,r:r['count'] is not None and r['count']!=x['target']),mean_inspected=statistics.mean(x['results'][k][top]['inspected'] for x in xs),mean_returned=statistics.mean(len(x['results'][k][top]['returned']) for x in xs))
 out['arms'][k]=by
print(json.dumps(out,indent=2,allow_nan=False))
