import json,sys,math,hashlib
from pathlib import Path
import numpy as np
from tick_phase import TickPhase,similarity

def probe(seed,sigma,fine,q):
 rng=np.random.default_rng(seed);d=1024;f=rng.normal(0,1/(2*np.pi*sigma),d);o=rng.random(d);x=TickPhase(f,o,fine,q)
 naive_f=np.rint(f*q).astype(np.int64);naive_o=np.rint(o*q).astype(np.int64)
 def naive(t):return ((naive_f*t+naive_o)%q).astype(np.uint8)
 rows=[]
 for anchor in(0,1024,10**6):
  for lag in(0,1,2,4,8,16,32,64,128,256):
   desired=math.exp(-.5*(lag/sigma)**2);continuous=float(np.cos(2*np.pi*f*lag).mean())
   # Compare emitted finite-resolution state as well as relative kernel.
   a=x.emit(anchor);b=x.emit(anchor+lag);target=np.rint(np.remainder(f*(anchor+lag)+o,1.)*q).astype(np.int64)%q
   rows.append(dict(anchor=anchor,lag=lag,ideal=desired,continuous=continuous,emitted=similarity(a,b,q),naive=similarity(naive(anchor),naive(anchor+lag),q),phase_match=float((b==target).mean()),naive_phase_match=float((naive(anchor+lag)==target).mean())))
 return dict(seed=seed,sigma=sigma,fine=fine,q=q,logical_rate_origin_bytes=x.logical_bytes,rows=rows)

def receipt_panels(root):
 paths=[root/'REL_ACQ_7611.json',root/'PHASE_ACQ_7613.json'];panels=[]
 for p in paths:
  data=json.loads(p.read_bytes());arms={'native':data}if 'lessons'in data else data['arms']
  for name,arm in arms.items():
   rows=[]
   for lesson in arm['lessons']:
    for i,c in enumerate(lesson['credit']):
     if c['ticks']:rows.append(dict(t=int(c['ticks'][0]),source=lesson['sid'],event_index=i))
   assert len({r['t']for r in rows})==len(rows)and rows==sorted(rows,key=lambda x:x['t'])
   panels.append((p.name,name,hashlib.sha256(p.read_bytes()).hexdigest(),rows))
 return panels

def observed(root):
 out=[]
 for file,name,sha,rows in receipt_panels(root):
  for seed in(8941,8943,8947,8949):
   rng=np.random.default_rng(seed);f=rng.normal(0,1/(2*np.pi*16),1024);o=rng.random(1024)
   for q in(4,8,16):
    x=TickPhase(f,o,24,q);code=[x.emit(row['t'])for row in rows];z=x.phase_fine(0);prev=0;exact=0
    for row in rows:
     t=row['t'];z=x.advance_fine(z,t-prev);prev=t;assert np.array_equal(z,x.phase_fine(t));exact+=1
    rec=[]
    for i,row in enumerate(rows):
     for jitter in(-8,-4,-2,-1,0,1,2,4,8):
      t=max(0,row['t']+jitter);cand=[j for j,r in enumerate(rows)if r['source']==row['source']];best=min(abs(rows[k]['t']-t)for k in cand);expected={j for j in cand if abs(rows[j]['t']-t)==best}
      h=x.emit(t);chosen=max(cand,key=lambda j:(similarity(h,code[j],q),-j));rec.append(dict(jitter=jitter,correct=chosen in expected,tie=len(expected)>1,selected_delta=abs(rows[chosen]['t']-t),min_delta=best))
    out.append(dict(file=file,arm=name,source_sha=sha,seed=seed,q=q,events=len(rows),exact_event_advances=exact,queries=rec))
 return out
if __name__=='__main__':
 out=Path(sys.argv[1]);root=Path(sys.argv[2]);rows=[probe(s,scale,f,q)for s in(8941,8943,8947,8949)for scale in(8,32,128)for f in(16,24,32)for q in(4,8,16)];obs=observed(root)
 out.write_text(json.dumps(dict(status='complete',rows=rows,observed=obs),indent=2)+'\n')
