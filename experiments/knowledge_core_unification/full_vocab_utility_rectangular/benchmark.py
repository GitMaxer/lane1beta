"""Synthetic Y43-sized full-vocabulary rectangular forecast, no native owner."""
import hashlib,json,resource,sys,time
import numpy as np
from rectangular import RectInput,choose

def sh(s):return hashlib.sha256(s.encode()).hexdigest()
def world(seed,mode):
 rng=np.random.default_rng(seed);n,m,v,d=72,54,50257,516;probe=tuple(f'train-{i//9}-{i%9:02}'for i in range(n));candidates=probe[:m];ctx=tuple(i//9 for i in range(n));y=(np.arange(n)%9).astype(np.int64);pt=np.column_stack([y[:m],np.full(m,v-1,np.int64)]);known=tuple(list(range(9))+[v-1]);S=rng.normal(0,.035,(n,v));S[np.arange(n),y]+=rng.uniform(-.05,.25,n)
 if mode=='easy':S[:,9:v-1]-=1.5
 else:
  S[:,9:v-1]-=1.0
  for i in range(n):
   if i%9>=5 or i in (67,71):S[i,1000+i]=S[i,y[i]]+(.1+.1*(i%3))
 X=rng.normal(size=(n,d));X/=np.linalg.norm(X,axis=1,keepdims=True);Z=np.stack([X[:m]+.1*rng.normal(size=(m,d)),X[:m]+.15*rng.normal(size=(m,d))],axis=1);Z/=np.linalg.norm(Z,axis=2,keepdims=True);C=np.einsum('ip,jqp->jqi',X,Z);G=np.full((m,2),.2,np.float64);E=np.empty((m,2,v),np.float64)
 for j in range(m):
  for p in (0,1):
   z=rng.normal(0,.08,v)
   if mode!='easy':z[(991*(j+1)+p*113)%(v-10)+9]+=12.
   z=np.exp(z-z.max());E[j,p]=-z/z.sum();E[j,p,pt[j,p]]+=1.
 return RectInput(probe,candidates,tuple(range(v)),y,np.ascontiguousarray(S),np.ascontiguousarray(C),G,E,np.ascontiguousarray(pt),ctx,known,(probe[67],probe[71]),tuple(sh('probe:'+s)for s in probe),tuple(sh('candidate:'+s)for s in candidates),'synthetic_oracle',sh(str(seed)))
def run():
 rows=[]
 for seed,mode in ((3761,'easy'),(3781,'hidden')):
  x=world(seed,mode);r={};times={}
  for method in ('shortlist','dense','bounded'):
   t=time.perf_counter();q=choose(x,prior=(0,1,2,3,4,5),quota=2,method=method,top_k=32);times[method]=time.perf_counter()-t;r[method]=q
  for k in ('chosen','receipts','before','after','objective'):assert r['dense'][k]==r['bounded'][k]
  assert all(q['probe_count']==72 and q['eligible_candidate_count']==54 and not set(q['chosen'])&set(x.missing_STOP)and len(q['before'])==72 for q in r.values())
  rows.append(dict(seed=seed,mode=mode,score_shape=list(x.baseline.shape),error_shape=list(x.errors.shape),missing_STOP_error_arrays=0,selected_overlap=len(set(r['shortlist']['chosen'])&set(r['bounded']['chosen'])),same_order=r['shortlist']['chosen']==r['bounded']['chosen'],timing_seconds=times,results=r))
 return dict(rows=rows,peak_process_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,scope='synthetic Y43-shaped 72 ONSET probes,54 eligible two-position candidates, two missing STOP in new contexts, no native owner')
if __name__=='__main__':
 x=run();open(sys.argv[1],'w').write(json.dumps(x,indent=2)+'\n')
 for r in x['rows']:
  q=r['results']['bounded'];print(r['seed'],r['mode'],'overlap',r['selected_overlap'],'same_order',r['same_order'],'certified',q['certified_rows'],'fallback',q['fallback_rows'],'work',q['score_cell_evaluations'],'dense',q['dense_candidate_cells'],'time',r['timing_seconds'])
 print('RSS',x['peak_process_rss_kib'])
