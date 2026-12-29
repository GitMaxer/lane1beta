import gzip,json,time,resource,itertools
import numpy as np
from contextual_geometry import *
SEEDS=(13301,13309,13313)
MODES=("mean","additive","shared","separate","contextual")
def run(seed,world):
 rng=np.random.default_rng(seed);n=32;c=4;rank=3
 x=np.array(list(itertools.product(range(n),range(n),range(c))),dtype=np.int16);a,b,g=x.T
 if world=="shared_low_rank":
  U=rng.normal(size=(n,rank));V=rng.normal(size=(n,rank));C=rng.normal(size=(c,rank))
  A=rng.normal(0,.18,(c,n));B=rng.normal(0,.18,(c,n));bias=rng.normal(0,.2,c)
  truth=np.sum(U[a]*V[b]*C[g],1)/np.sqrt(rank)+A[g,a]+B[g,b]+bias[g]
 else:truth=rng.normal(size=len(x))
 observed=truth+rng.normal(0,.08,len(x));fit=[];cal=[];test=[]
 for k in range(c):
  ids=rng.permutation(np.flatnonzero(g==k));nf=358 if k<3 else 102;nc=205
  fit.extend(ids[:nf]);cal.extend(ids[nf:nf+nc]);test.extend(ids[nf+nc:])
 fit=np.array(fit);cal=np.array(cal);test=np.array(test)
 assert len(set(fit)&set(cal))==len(set(fit)&set(test))==len(set(cal)&set(test))==0
 assert len(fit)+len(cal)+len(test)==len(x)
 # Source observations are shared, methods never consume true unobserved outputs.
 actual={};summary={}
 for mode in MODES:
  t=time.perf_counter()
  if mode=="mean":
   mu=np.array([observed[fit][g[fit]==k].mean()for k in range(c)]);p=mu[g];loss=None;params=len(mu)
  else:
   models=[]
   for init in range(3):
    m=Geometry(n,c,rank,mode,seed=seed*10+init);z=m.fit(x[fit],observed[fit]);models.append((z,init,m))
   loss,_,m=min(models,key=lambda z:(z[0],z[1]));p=m.predict(x);params=sum(z.size for z in m.p.values())
   unknown,valid=m.safe_predict(np.array([[n,0,0],[0,0,c],[-1,0,0]],dtype=int));assert not valid.any() and np.isnan(unknown).all()
  h=quantile(np.abs(observed[cal]-p[cal]))
  stats={}
  for k in range(c):
   ix=test[g[test]==k];y=observed[ix];pred=p[ix];local=quantile(np.abs(observed[cal[g[cal]==k]]-p[cal[g[cal]==k]]))
   s={"n":len(ix),"rmse":float(np.sqrt(np.mean((pred-y)**2))),"latent_rmse":float(np.sqrt(np.mean((pred-truth[ix])**2))),"pooled_cover":float(np.mean(np.abs(pred-y)<=h)),"local_cover":float(np.mean(np.abs(pred-y)<=local)),"pooled_half":h,"local_half":local}
   for name,edges in (("coarse",[0]),("fine",[-.65,0,.65])):
    target=ordinal(y,edges);forced=ordinal(pred,edges);s[name+"_forced"]=int((forced==target).sum())
    for tag,q in (("pooled",h),("local",local)):
     yhat=interval_class(pred,q,edges);s[name+"_"+tag+"_accept"]=int((yhat>=0).sum());s[name+"_"+tag+"_correct"]=int(((yhat>=0)&(yhat==target)).sum())
   stats[str(k)]=s
  summary[mode]={"nparam":params,"loss":loss,"seconds":time.perf_counter()-t,"stats":stats};actual[mode]=p.tolist()
 return {"seed":seed,"world":world,"summary":summary,"raw":{"x":x.tolist(),"observed":observed.tolist(),"truth":truth.tolist(),"fit":fit.tolist(),"cal":cal.tolist(),"test":test.tolist(),"pred":actual}}
if __name__=="__main__":
 for seed in SEEDS:
  for world in ("shared_low_rank","random"):
   r=run(seed,world)
   fn=f"geometry_w25_{seed}_{world}.json.gz"
   with open(fn,"wb")as raw, gzip.GzipFile(filename="",fileobj=raw,mode="wb",mtime=0,compresslevel=5)as fp:fp.write(json.dumps(r,sort_keys=True,separators=(",",":"),allow_nan=False).encode())
   print(json.dumps({k:v for k,v in r.items()if k!="raw"},sort_keys=True),flush=True)
