"""Reporting-only detached independent replay score comparison; no new model law."""
import argparse,json,resource,time
from pathlib import Path
import numpy as np
from experiment_a18 import world,stats,solve,Ledger,augment,AX,OLD,NEW,A,SEEDS

def run(seed):
 xa,oa,xb,ob,xv,yv,xt,yt,meta=world(seed);rng=np.random.default_rng(seed+1000);wrong=ob.copy();events=[]
 for j in range(AX):
  ii=rng.permutation(np.flatnonzero(ob[:,j]>=0))[:256];assert len(ii)==256
  for i in ii[:128]:t=int(ob[i,j]);bad=(t+1)%NEW;wrong[i,j]=bad;events.append((int(i),j,bad,t))
  for i in ii[128:]:events.append((int(i),j,int(ob[i,j]),-1))
 G,b=stats(xa,oa,OLD);L=Ledger(xb,A,wrong,G,b);L.append_batch(L.uid);correction_gram_exact=0;untouched_exact=0
 for i,j,e,n in events:
  gram=L.G[j].copy();others=[(g.tobytes(),v.tobytes())for k,(g,v)in enumerate(zip(L.G,L.b))if k!=j];L.change(A+i,j,e,xb[i],n)
  if n>=0:assert np.array_equal(gram,L.G[j]);correction_gram_exact+=1
  assert others==[(g.tobytes(),v.tobytes())for k,(g,v)in enumerate(zip(L.G,L.b))if k!=j];untouched_exact+=1
 W=solve(L.G,L.b);g,b=stats(np.r_[xa,xb],np.r_[oa,L.labels],NEW);R=solve(g,b);a=augment(np.r_[xv,xt]);maximum=0.;flips=0;rows=0
 for w,r in zip(W,R):
  p=a@w;q=a@r;maximum=max(maximum,float(np.max(np.abs(p-q))));flips+=int(np.sum(p.argmax(axis=1)!=q.argmax(axis=1)));rows+=len(p)
 return dict(seed=seed,score_max_abs=maximum,winner_flips=flips,axis_decisions=rows,correction_gram_exact=correction_gram_exact,all_event_untouched_heads_exact=untouched_exact)

def main():
 p=argparse.ArgumentParser();p.add_argument('out',type=Path);a=p.parse_args();start=time.perf_counter();rows=[run(s)for s in SEEDS];a.out.write_text(json.dumps(dict(rows=rows,runtime_s=time.perf_counter()-start,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),indent=2)+'\n');print(rows)
if __name__=='__main__':main()
