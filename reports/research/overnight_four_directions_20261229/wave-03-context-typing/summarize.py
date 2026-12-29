import json,sys,collections
from pathlib import Path
from probe import cos
d=json.loads(Path(sys.argv[1]).read_text())
out={'source':d['source'],'physical_ticks':d['physical_ticks'],'sll_updates':d['sll_updates'],'queries':len(d['observations']),'arms':{},'contrast':{}}
for k in ('stock','anchor','pre','ordered'):
 by={}
 for variant in sorted({x['variant'] for x in d['observations']}):
  xs=[x for x in d['observations'] if x['variant']==variant]
  def count(f):return sum(f(x,x['results'][k]) for x in xs)
  licensed=xs[0]['licensed']
  by[variant]=dict(n=len(xs),licensed=licensed,top1=count(lambda x,r:x['target'] is not None and r['top1']==x['target']),top5=count(lambda x,r:x['target'] is not None and x['target'] in r['returned']),all_same=count(lambda x,r:bool(x['all_same']) and set(x['all_same']).issubset(r['returned'])),gate_correct=count(lambda x,r:x['target'] is not None and r['gate']==x['target']),gate_false=count(lambda x,r:r['gate'] is not None and r['gate']!=x['target']),gate_abstain=count(lambda x,r:r['gate'] is None),rank_correct={m:count(lambda x,r:x['target'] is not None and r['rank'][m]==x['target']) for m in ('pre','post','residual')},rank_proposed={m:count(lambda x,r:r['rank'][m] is not None) for m in ('pre','post','residual')})
 out['arms'][k]=by
cs=[]
for bank in d['banks']:
 for f in range(8):
  a,b=[o for o in bank['owners'].values() if o['family']==f]
  assert a['source']==b['source']
  cs.append(dict(seed=bank['seed'],family=f,same_bag=sorted(a['receipt'][:2])==sorted(b['receipt'][:2]),pre_cos=cos(a['pre'],b['pre']),post_cos=cos(a['post'],b['post']),order_cos=cos(a['residual'],b['residual']),codes_same={k:[u==v for u,v in zip(a['codes'][k],b['codes'][k])] for k in a['codes']}))
out['contrast']['pairs']=cs
for m in ('pre_cos','post_cos','order_cos'):
 v=[x[m] for x in cs];out['contrast'][m]=[min(v),sum(v)/len(v),max(v)]
out['contrast']['shard3_equal']={k:sum(x['codes_same'][k][3] for x in cs) for k in ('stock','anchor','pre','ordered')}
print(json.dumps(out,indent=2,allow_nan=False))
