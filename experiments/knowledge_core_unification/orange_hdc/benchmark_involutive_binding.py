import json,sys,hashlib,itertools,statistics
from pathlib import Path
import numpy as np
from involutive_binding import make

def records(root):
 panels=[]
 for name in('REL_ACQ_7611.json','PHASE_ACQ_7611.json','PHASE_ACQ_7613.json'):
  path=root/name;data=json.loads(path.read_bytes());arms={'native':data}if 'lessons'in data else data['arms'];sha=hashlib.sha256(path.read_bytes()).hexdigest()
  for arm,report in arms.items():
   items=[]
   for phase,rows in report.get('evaluations',{}).items():
    for sid,r in rows.items():
     if not sid.startswith('train-'):continue
     for row in r.get('rows',[]):
      if row.get('position')==0 and row.get('eventful')and 'feature'in row:items.append(dict(source=sid,phase=phase,feature=row['feature'],sha=row['feature_sha']))
   for lesson in report.get('lessons',[]):
    for j,row in enumerate(lesson.get('witnesses',[])):
     sid=row.get('source','')
     if sid.startswith('train-') and row.get('source_bound')and 'feature'in row:items.append(dict(source=sid,phase='witness',feature=row['feature'],sha=row['feature_sha']))
   # Dedup exact source+feature bytes only, no target/score access.
   unique={(r['source'],r['sha']):r for r in items};r=[]
   for v in unique.values():
    x=np.array(v['feature'],dtype=np.float64)
    if len(x)==516 and np.all(np.isfinite(x))and np.linalg.norm(x)>0:r.append((v['source'],x/np.linalg.norm(x),v['sha']))
   if len(r)>1:panels.append((name,arm,sha,r))
 return panels

def aggregate(vals):return dict(n=len(vals),mean=float(np.mean(vals)),median=float(np.median(vals)),max=float(np.max(vals)),p95=float(np.quantile(vals,.95)))if len(vals)else dict(n=0)

def run(root):
 out=[]
 for file,arm,sha,rows in records(root):
  ids=[x[0]for x in rows];f=np.stack([x[1]for x in rows]);contexts=[s.split('-')[1]for s in ids];same=np.equal.outer(contexts,contexts);a,b=np.triu_indices(len(f),1);ss=same[a,b];raw=(f@f.T)[a,b]
  # For independent sign binding, variance = sum_j x_j² y_j².
  overlap=(f*f)@(f*f).T;effective=1/np.maximum(overlap[a,b],1e-30);energy=np.sort(f*f,axis=1)[:,-8:].sum(1)
  for seed in(8971,8973,8977,8979):
   for mode in('raw','shared','sign','swap'):
    z=np.stack([make(seed,516,('observed-context',ctx,'giver','partner'),mode).transform(x)for ctx,x in zip(contexts,f)]);scores=(z@z.T)[a,b];err=float(np.max(np.abs(scores[ss]-raw[ss])))if ss.any()else 0.;assert err<1e-12
    out.append(dict(file=file,arm=arm,source_sha=sha,seed=seed,mode=mode,observations=len(f),within_error=err,cross=aggregate(np.abs(scores[~ss])),raw_effective_dimension=aggregate(effective[~ss]),top8_energy=aggregate(energy)))
 return out
if __name__=='__main__':
 p=Path(sys.argv[1]);r=run(Path(sys.argv[2]));p.write_text(json.dumps(dict(status='complete',rows=r),indent=2)+'\n')
