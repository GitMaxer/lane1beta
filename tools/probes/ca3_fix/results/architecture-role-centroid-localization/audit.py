"""Detached audit of previously measured actual native role receipts; no new native run."""
import gzip,json,hashlib,sys
from pathlib import Path
import numpy as np
root=Path(__file__).parent.parent
def norm(x):
 x=np.asarray(x,dtype=np.float64);n=np.linalg.norm(x)
 return x/n if n>1e-12 else None
def vector(row,channel):
 if channel=='read':
  if not row['full_rank'][0]['eventful']:return None
  return norm(row['distributions'][0]['read']['values'])
 return norm(row['prep'][0][channel]['values'])
def evaluate(train,test,channel):
 ids=sorted({x['target']for x in train})
 assert len(ids)==4
 def fit(rows):
  group={k:[]for k in ids}
  for z in rows:
   v=vector(z,channel)
   if v is not None:group[z['target']].append(v)
  return {k:norm(np.mean(v,axis=0))for k,v in group.items()if v}, {k:len(v)for k,v in group.items()}
 def score(z,centers):
  v=vector(z,channel)
  if len(centers)!=4 or v is None or any(x is None for x in centers.values()):return None
  scores={k:float(v@p)for k,p in centers.items()}
  k=z['target'];best=max(ids,key=lambda i:(scores[i],-i))
  return {'pred':best,'correct':best==k,'margin':scores[k]-max(v for j,v in scores.items()if j!=k),'scores':scores}
 centers,support=fit(train)
 loo=[score(z,fit([x for x in train if x['case_id']!=z['case_id']])[0])for z in train]
 rows=[]
 for z in test:
  sc=score(z,centers)
  rows.append({'case':z['case_id'],'target':z['target'],'native_first':z['first_correct'],'native_exact':z['exact_eos'],'native_event':z['full_rank'][0]['eventful'],'native_rank':z['full_rank'][0]['rank'],'native_margin':z['full_rank'][0]['margin'],'centroid':sc})
 return {'support':support,'loo_n':sum(x is not None for x in loo),'loo_correct':sum(bool(x and x['correct'])for x in loo),'rows':rows,
  'qualified':sum(z['centroid'] is not None for z in rows),'correct':sum(bool(z['centroid']and z['centroid']['correct'])for z in rows),
  'mean_margin':float(np.mean([z['centroid']['margin']for z in rows if z['centroid']is not None]))if any(z['centroid']is not None for z in rows)else None}
out={}
for d,seeds,arms in [('architecture-role-bilinear-cue',(2063,2069),('neutral','intact')),('architecture-role-bilinear-fresh',(2153,2161),('neutral','intact','reverse'))]:
 for seed in seeds:
  for arm in arms:
   tag=f'{seed}-{arm}';p=root/d/f'{tag}-results'/f'{tag}-main.jsonl.gz'
   n=[json.loads(l)for l in gzip.open(p,'rt')]
   rows=[z['row']for z in n if z['stage']=='free'and z['label']=='after_A720'and z['row']['contrast']=='active']
   assert len(rows)==24
   train=[z for z in rows if z['split']=='train'];cross=[z for z in rows if z['pair'].split('-')[1].endswith(('_p2','_p3'))];new=[z for z in rows if z['split']=='heldout'and z not in cross]
   assert len(train)==len(cross)==len(new)==8
   assert all(z['full_rank'][0]['full_vocabulary_count']==50257 for z in rows)
   entry={'source':d,'receipt_sha':hashlib.sha256(p.read_bytes()).hexdigest(),'train_events':sum(z['full_rank'][0]['eventful']for z in train),'native_cross_exact':sum(z['exact_eos']for z in cross),'native_cross_first':sum(z['first_correct']for z in cross),'native_cross_available':sum(z['full_rank'][0]['eventful']for z in cross)}
   for panel,items in [('crossed',cross),('new_object',new)]:
    entry[panel]={ch:evaluate(train,items,ch)for ch in ('raw','chosen','read')}
   out[tag]=entry
print(json.dumps(out,indent=2,allow_nan=False))
