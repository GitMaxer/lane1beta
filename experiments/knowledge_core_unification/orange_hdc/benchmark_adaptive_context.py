import json,sys,hashlib,time,statistics
from pathlib import Path
import numpy as np
from adaptive_context_binding import Allocator

def physical(rows,train_only=False):
 out=[]
 for sid,result in rows.items():
  if not (sid.startswith('train-')or sid.startswith('held-'))or(train_only and not sid.startswith('train-')):continue
  for v in result.get('rows',[]):
   if v.get('position')==0 and v.get('eventful')and 'feature'in v:
    x=np.array(v['feature'],dtype=np.float64);n=np.linalg.norm(x)
    if n>0 and len(x)==516 and np.all(np.isfinite(x)):out.append((sid,sid.split('-')[1],x/n));break
 return out

def measure(rows,code):
 if len(rows)<2:return None
 z=np.stack([code[c].transform(x)for sid,c,x in rows]);f=np.stack([x for sid,c,x in rows]);cs=[c for sid,c,x in rows];ids=[sid for sid,c,x in rows];i,j=np.triu_indices(len(z),1);same=np.equal.outer(cs,cs)[i,j];raw=(f@f.T)[i,j];v=(z@z.T)[i,j]
 assert not same.any()or np.max(np.abs(v[same]-raw[same]))<1e-12
 def stat(a):return dict(n=len(a),mean=float(np.mean(a)),max=float(np.max(a)))if len(a)else dict(n=0)
 held=np.array([s.startswith('held-')for s in ids]);novel=np.array([s.split('-')[2]!='0'for s in ids]);return dict(cross=stat(np.abs(v[~same])),held_cross=stat(np.abs(v[(~same)&(held[i]|held[j])])),new_identity_cross=stat(np.abs(v[(~same)&(novel[i]|novel[j])])),rows=len(rows))

def run(root,hdc):
 data=Path(root)/'REL_ACQ_7611.json';saved=json.loads(data.read_bytes());panels=[('REL_7611',hashlib.sha256(data.read_bytes()).hexdigest(),saved['evaluations']['2'],{'A4':saved['evaluations']['4'],'A6':saved['evaluations']['6']})]
 native=json.loads(Path(hdc).read_bytes());raw=native['arms']['raw'];assert raw['root_restored']and raw['outcome'];e=raw['evaluations'];# Avoid hashing in-progress other arms; pin exact raw-arm JSON bytes.
 rawsha=hashlib.sha256(json.dumps(raw,sort_keys=True,separators=(',',':'),ensure_ascii=False).encode()).hexdigest();panels.append(('HDC06_raw_8921',rawsha,e['A2'],{k:e[k]for k in('A4','A6','B3')}));out=[]
 for name,sha,fit,test in panels:
  early=physical(fit,True);assert set(c for _,c,_ in early)=={'0','1'}
  for seed in(9011,9013,9017,9019):
   a=Allocator(seed,516,16);t=time.perf_counter()
   for c in ('0','1'):a.allocate(c,np.stack([x for _,cx,x in early if cx==c]))
   cost=time.perf_counter()-t;candidates={k:v.candidate for k,v in a.choices.items()}
   for mode,code in [('fixed',{c:a.code(c,0)for c in('0','1')}),('adaptive',{c:a.choices[c].transform for c in('0','1')})]:
    out.append(dict(panel=name,source_sha=sha,seed=seed,mode=mode,choice=candidates if mode=='adaptive'else {'0':0,'1':0},fit=measure(early,code),evaluations={k:measure(physical(v),code)for k,v in test.items()},allocation_seconds=cost if mode=='adaptive'else 0.))
 return out
if __name__=='__main__':
 p=Path(sys.argv[1]);r=run(Path(sys.argv[2]),Path(sys.argv[3]));p.write_text(json.dumps(dict(status='complete',rows=r),indent=2)+'\n')
