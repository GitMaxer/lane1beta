"""Detached train-only centroid contrast in actually observed first-read features.
No model weights, generation, targets, policy or native receipts are changed.
This is binary geometry; not full-vocabulary decoding or native acquisition.
"""
import json,sys,numpy as np
from pathlib import Path
r=[json.loads(l)for l in Path(sys.argv[1]).read_text().splitlines()]
a={x['case']:x['row']for x in r if x['stage']=='free' and x['label']=='after_A360' and x['row']['family']=='A'}
start=next(x for x in r if x['stage']=='start')
labels=list(dict.fromkeys(x['color']for x in start['cases'] if x['family']=='A'))
assert len(labels)==2
def get(split,i,k):
 row=a[f'A-{split}-{i}-{k}']
 return np.array(row['distributions'][0]['read']['values'],dtype=float) if row['distributions'] and row['distributions'][0]['eventful'] else None
train=[[get('train',i,k) for i in range(2)]for k in labels]
if any(x is None for z in train for x in z):print(json.dumps({'status':'abstain_silent_train'}));sys.exit()
means=[np.stack(z).mean(0)for z in train]
d=means[0]-means[1];center=(means[0]+means[1])*.5
out={'status':'geometry_only','labels':labels,'contrast_norm':float(np.linalg.norm(d)),'rows':[]}
for split in ('train','heldout'):
 for i in range(2):
  for j,k in enumerate(labels):
   q=get(split,i,k);row=a[f'A-{split}-{i}-{k}']
   projection=None if q is None else float((q-center)@d)
   out['rows'].append({'split':split,'case':f'A-{split}-{i}-{k}','signed_train_only_projection':projection,'binary_correct':None if projection is None or projection==0 else bool((projection>0)==(j==0)),'native_exact':row['exact_eos'],'native_first_rank':row['full_rank'][0].get('rank') if row['full_rank'] else None,'native_first_margin':row['full_rank'][0].get('margin') if row['full_rank'] else None})
print(json.dumps(out,indent=2,allow_nan=False))
