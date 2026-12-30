"""Synthetic full-vocabulary prospective equivalence, no native owner."""
import hashlib,json,resource,sys,time
import numpy as np
from full_utility import Input,choose


def world(seed,mode,n=36,v=50257):
 rng=np.random.default_rng(seed);known=tuple(list(range(9))+[v-1]);y=(np.arange(n)%9).astype(np.int64);pt=np.column_stack([y,np.full(n,v-1,dtype=np.int64)])
 S=rng.normal(0,.035,(n,v));S[np.arange(n),y]+=rng.uniform(-.05,.25,n)
 if mode=='easy':S[:,9:v-1]-=1.5
 elif mode=='close':S[:,9:v-1]*=.08
 elif mode=='high_omitted':S[:,9:v-1]+=.15
 elif mode=='asymmetric_hidden':
  S[:,9:v-1]-=1.0
  for i in range(n):
   if i%9>=5:S[i,1000+i]=S[i,y[i]]+(.1+.1*(i%3))
 X=rng.normal(size=(n,516));X/=np.linalg.norm(X,axis=1,keepdims=True)
 Z=np.stack([X+.1*rng.normal(size=X.shape),X+.15*rng.normal(size=X.shape)],axis=1);Z/=np.linalg.norm(Z,axis=2,keepdims=True)
 C=np.einsum('ip,jqp->jqi',X,Z);G=np.full((n,2),.2,np.float64)
 E=np.empty((n,2,v),np.float64)
 for j in range(n):
  for p in (0,1):
   t=pt[j,p];scores=rng.normal(0,.08,v)
   if mode in ('high_omitted','asymmetric_hidden'):scores[(991*(j+1)+p*113)% (v-10)+9]+=12.
   z=np.exp(scores-scores.max());E[j,p]=-z/z.sum();E[j,p,t]+=1.
 return Input(tuple(f'train-{i//9}-{i%9:02}'for i in range(n)),tuple(range(v)),y,np.ascontiguousarray(S),np.ascontiguousarray(C),G,E,np.ascontiguousarray(pt),tuple(i//9 for i in range(n)),known,'synthetic_oracle',tuple(hashlib.sha256(f'synthetic:{seed}:{i}'.encode()).hexdigest()for i in range(n)),hashlib.sha256(f'synthetic:{seed}'.encode()).hexdigest())

def run():
 rows=[]
 for seed,mode in ((3719,'easy'),(3733,'close'),(3761,'high_omitted'),(3779,'asymmetric_hidden')):
  x=world(seed,mode);r={};times={}
  for method in ('shortlist','dense','bounded'):
   t=time.perf_counter();q=choose(x,method=method,top_k=32);times[method]=time.perf_counter()-t;r[method]=q
  for key in ('chosen','receipts','before','after','objective'):assert r['dense'][key]==r['bounded'][key]
  rows.append(dict(seed=seed,mode=mode,timing_seconds=times,selected_overlap=len(set(r['shortlist']['chosen'])&set(r['bounded']['chosen'])),same_order=r['shortlist']['chosen']==r['bounded']['chosen'],result=r))
 return dict(rows=rows,peak_process_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,scope='synthetic source-like full vocabulary score/error matrices; no actual native owner, no held labels')
if __name__=='__main__':
 x=run();open(sys.argv[1],'w').write(json.dumps(x,indent=2)+'\n')
 for r in x['rows']:
  q=r['result']['bounded'];print(r['seed'],r['mode'],'overlap',r['selected_overlap'],'same_order',r['same_order'],'certified',q['certified_rows'],'fallback',q['fallback_rows'],'work',q['score_cell_evaluations'],'dense',q['dense_candidate_cells'],'seconds',r['timing_seconds'])
 print('RSS',x['peak_process_rss_kib'])
