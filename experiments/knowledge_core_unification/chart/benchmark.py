"""Fresh synthetic source-granular qualification; aggregate only."""
import argparse,json,resource,time
from pathlib import Path
import numpy as np
from scoped_charts import ScopedCharts,rmse
N=24;NEW=4;C=4;K=48;SEEDS=(701,709,719);WORLDS=('shared','mixed','arbitrary')
def world(seed,kind):
 rng=np.random.default_rng(seed);parent=np.arange(N+NEW)%4;p=rng.normal(size=(4,3));U=p[parent]+.7*rng.normal(size=(N+NEW,3));V=rng.normal(size=(C,K,3));bias=rng.normal(0,.15,(C,K));truth=np.einsum('ir,ckr->ick',U,V)/np.sqrt(3)+bias[None]
 if kind=='mixed':
  U2=rng.normal(size=(4,3))[parent]+.7*rng.normal(size=(N+NEW,3));V2=rng.normal(size=(K,3));truth[:,2]=U2@V2.T/np.sqrt(3)+bias[2];truth[:,3]=rng.normal(size=(N+NEW,K))
 if kind=='arbitrary':truth=rng.normal(size=truth.shape)
 observed=truth+rng.normal(0,.08,size=truth.shape);splits={}
 for stage,ids,bounds in [('old',range(N),(28,36,42)),('new',range(N,N+NEW),(8,14,20))]:
  rows=[[],[],[],[]]
  for i in ids:
   for c in range(C):
    z=rng.permutation(K);parts=np.split(z,bounds)
    for t,b in enumerate(parts):rows[t].extend((i,c,int(j))for j in b)
  splits[stage]=[(np.asarray(x,dtype=np.int64),observed[tuple(np.asarray(x).T)])for x in rows]
 return parent,splits

def evaluate(state,rows,truth):
 pred=[state.predict(tuple(map(int,x)))for x in rows];ok=np.array([p['status']=='CONDITIONAL_PREDICTION'for p in pred]);val=np.array([p['value']if p['value']is not None else 0 for p in pred]);w=np.array([p.get('width')or 0 for p in pred]);raw={key:rmse(np.array([state.raw(tuple(map(int,x)),key)for x in rows]),truth)for key in ('shared','local','prior','mean')}
 return dict(n=len(rows),accept=int(ok.sum()),admitted_rmse=rmse(val[ok],truth[ok])if ok.any()else None,interval_hit=int((ok&(np.abs(val-truth)<=w)).sum()),raw=raw,by_context=[dict(context=j,n=int((rows[:,1]==j).sum()),accept=int((ok&(rows[:,1]==j)).sum()),interval_hit=int((ok&(rows[:,1]==j)&(np.abs(val-truth)<=w)).sum()))for j in range(C)])

def run(seed,kind):
 parent,s=world(seed,kind);(f,yf),(v,yv),(q,yq),(t,yt)=s['old'];(nf,nyf),(nv,nyv),(nq,nyq),(nt,nyt)=s['new'];t0=time.perf_counter();old=ScopedCharts.fit(N,C,K,parent[:N],f,yf,v,yv,q,yq,seed);fittime=time.perf_counter()-t0;h=old.base_digest();oldraw=np.array([[old.raw(tuple(map(int,x)),mode)for mode in ('shared','local','prior','mean')]for x in t]);oldbefore=[old.predict(tuple(map(int,x)))for x in t];assert all(old.predict((int(i),0,0))['status']=='UNKNOWN'for i in range(N,N+NEW));state=old;t0=time.perf_counter()
 for i in range(N,N+NEW):
  a=nf[:,0]==i;b=nv[:,0]==i;c=nq[:,0]==i;state=state.extend(i,int(parent[i]),nf[a],nyf[a],nv[b],nyv[b],nq[c],nyq[c]);assert state.base_digest()==h
 extendtime=time.perf_counter()-t0;assert state.base_digest()==h;afterraw=np.array([[state.raw(tuple(map(int,x)),mode)for mode in ('shared','local','prior','mean')]for x in t]);assert np.array_equal(oldraw,afterraw)and oldbefore==[state.predict(tuple(map(int,x)))for x in t]
 t0=time.perf_counter();full=ScopedCharts.fit(N+NEW,C,K,parent,np.r_[f,nf],np.r_[yf,nyf],np.r_[v,nv],np.r_[yv,nyv],np.r_[q,nq],np.r_[yq,nyq],seed);fulltime=time.perf_counter()-t0;fullraw=np.array([[full.raw(tuple(map(int,x)),mode)for mode in ('shared','local','prior','mean')]for x in t]);old_drift=float(np.sqrt(np.mean((oldraw[:,:2]-fullraw[:,:2])**2)))
 return dict(seed=seed,world=kind,old_choices=list(old.choices),new_choices=[list(e.choices)for e in state.extensions],full_choices=list(full.choices),old_base_digest=h,old_exact=True,unknown_before=True,old_result=evaluate(old,t,yt),local_new=evaluate(state,nt,nyt),full_new=evaluate(full,nt,nyt),full_old=evaluate(full,t,yt),full_old_raw_drift=old_drift,fit_counts=[len(f),len(v),len(q),len(t)],new_counts=[len(nf),len(nv),len(nq),len(nt)],base_numeric_bytes=old.base_nbytes(),new_numeric_bytes=sum(z.nbytes()for z in state.extensions),full_numeric_bytes=full.base_nbytes(),witness_count=len(state.witness_keys),fit_seconds=fittime,local_extension_seconds=extendtime,full_refit_seconds=fulltime)

def main():
 p=argparse.ArgumentParser();p.add_argument('out',type=Path);a=p.parse_args();t=time.perf_counter();rows=[]
 for seed in SEEDS:
  for mode in WORLDS:
   r=run(seed,mode);rows.append(r);print(seed,mode,'old',r['old_choices'],'new scopes',sum(z is not None for x in r['new_choices']for z in x),'new RMSE',r['local_new']['raw'],'held',r['local_new']['admitted_rmse'],flush=True)
 a.out.write_text(json.dumps(dict(rows=rows,runtime_seconds=time.perf_counter()-t,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),allow_nan=False,indent=2)+'\n')
if __name__=='__main__':main()
