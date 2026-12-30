"""Postflight common-admitted-row comparison and explicit memory accounting."""
import argparse,json,sys,time
from pathlib import Path
import numpy as np
from scoped_charts import ScopedCharts,local_fit,rmse
from benchmark import world,N,NEW,C,K,SEEDS,WORLDS

def run(seed,kind):
 p,s=world(seed,kind);(f,yf),(v,yv),(q,yq),(t,yt)=s['old'];(nf,nyf),(nv,nyv),(nq,nyq),(nt,nyt)=s['new'];old=ScopedCharts.fit(N,C,K,p[:N],f,yf,v,yv,q,yq,seed);state=old
 for i in range(N,N+NEW):
  a=nf[:,0]==i;b=nv[:,0]==i;c=nq[:,0]==i;state=state.extend(i,int(p[i]),nf[a],nyf[a],nv[b],nyv[b],nq[c],nyq[c])
 full=ScopedCharts.fit(N+NEW,C,K,p,np.r_[f,nf],np.r_[yf,nyf],np.r_[v,nv],np.r_[yv,nyv],np.r_[q,nq],np.r_[yq,nyq],seed);aa=[state.predict(tuple(map(int,x)))for x in nt];bb=[full.predict(tuple(map(int,x)))for x in nt];mask=np.array([a['value']is not None and b['value']is not None for a,b in zip(aa,bb)]);a0=np.array([a['value']or 0. for a in aa]);b0=np.array([b['value']or 0. for b in bb]);z=[];w=[];y=[]
 for i in range(N,N+NEW):
  e=state.extensions[i-N];fi=nf[nf[:,0]==i];yi=nyf[nf[:,0]==i];sfit=np.isin(fi[:,1],[j for j,x in enumerate(old.choices)if x=='shared']);U=local_fit(old.shared,fi[sfit,1]*K+fi[sfit,2],yi[sfit],np.zeros(old.shared.U.shape[1]));wrong=local_fit(old.shared,fi[sfit,1]*K+fi[sfit,2],yi[sfit],old.shared.U[np.asarray(old.parent)==((e.parent+1)%4)].mean(0))
  for j,mode in enumerate(e.choices):
   if mode is None:continue
   ix=(nt[:,0]==i)&(nt[:,1]==j);arg=nt[ix,2];yy=nyt[ix];factor=old.shared if mode=='shared'else old.local[j];slot=arg+j*K if mode=='shared'else arg
   if mode=='shared':u=U;uw=wrong
   else:
    m=fi[:,1]==j;u=local_fit(factor,fi[m,2],yi[m],np.zeros(factor.U.shape[1]));uw=local_fit(factor,fi[m,2],yi[m],factor.U[np.asarray(old.parent)==((e.parent+1)%4)].mean(0))
   z.extend(factor.center[slot]+factor.V[slot]@u);w.extend(factor.center[slot]+factor.V[slot]@uw);y.extend(yy)
 def deep_set_bytes(s):return sys.getsizeof(s)+sum(sys.getsizeof(x)+sum(sys.getsizeof(v)for v in x)for x in s)
 return dict(seed=seed,world=kind,intersection=int(mask.sum()),local_common_rmse=rmse(a0[mask],nyt[mask])if mask.any()else None,full_common_rmse=rmse(b0[mask],nyt[mask])if mask.any()else None,zero_parent_prior_rmse=rmse(np.array(z),np.array(y))if y else None,wrong_parent_prior_rmse=rmse(np.array(w),np.array(y))if y else None,parent_control_count=len(y),old_witness_set_deep_bytes=deep_set_bytes(old.witness_keys),new_witness_set_deep_bytes=deep_set_bytes(state.witness_keys),python_version=sys.version)
def main():
 p=argparse.ArgumentParser();p.add_argument('out',type=Path);a=p.parse_args();rows=[run(s,w)for s in SEEDS for w in WORLDS];a.out.write_text(json.dumps(rows,allow_nan=False,indent=2)+'\n')
if __name__=='__main__':main()
