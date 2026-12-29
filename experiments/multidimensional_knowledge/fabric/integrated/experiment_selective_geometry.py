import gzip,json,itertools,time
import numpy as np
from contextual_geometry import *
SEEDS=(13411,13417,13421)
WORLDS=("all_shared","mixed","all_random")
def run(seed,world):
 rng=np.random.default_rng(seed);n=32;c=4;rank=3
 x=np.array(list(itertools.product(range(n),range(n),range(c))),dtype=np.int16);a,b,g=x.T
 U=rng.normal(size=(n,rank));V=rng.normal(size=(n,rank));C=rng.normal(size=(c,rank))
 bias=rng.normal(0,.15,c);A=rng.normal(0,.16,(c,n));B=rng.normal(0,.16,(c,n))
 truth=np.sum(U[a]*V[b]*C[g],1)/np.sqrt(rank)+bias[g]+A[g,a]+B[g,b]
 if world=="mixed":
  k=g==2;u=rng.normal(size=(n,rank));v=rng.normal(size=(n,rank));truth[k]=(u[a[k]]*v[b[k]]).sum(1)/np.sqrt(rank)
  truth[g==3]=rng.normal(size=(g==3).sum())
 elif world=="all_random":truth=rng.normal(size=len(x))
 observed=truth+rng.normal(0,.08,len(x));fit=[];select=[];cal=[];test=[]
 for k in range(c):
  ids=rng.permutation(np.flatnonzero(g==k));nf=358 if k in (0,2)else 154
  fit.extend(ids[:nf]);select.extend(ids[nf:nf+154]);cal.extend(ids[nf+154:nf+308]);test.extend(ids[nf+308:])
 fit,select,cal,test=map(np.array,(fit,select,cal,test))
 assert len(set(np.r_[fit,select,cal,test]))==len(x)
 candidates={};support={};parameters={};time_start=time.perf_counter()
 mu=np.array([observed[fit][g[fit]==k].mean()for k in range(c)])
 candidates["mean"]=mu[g];support["mean"]=tuple(range(c));parameters["mean"]=4
 specs=[("additive","additive",tuple(range(c))),("separate","separate",tuple(range(c))),("global","contextual",tuple(range(c)))]
 specs += [(f"pair{a}{b}","contextual",(a,b))for a,b in itertools.combinations(range(c),2)]
 for name,mode,contexts in specs:
  ix=fit[np.isin(g[fit],contexts)];runs=[]
  for j in range(3):
   model=Geometry(n,c,rank,mode,seed=seed*10+j);loss=model.fit(x[ix],observed[ix]);runs.append((loss,j,model))
  _,_,m=min(runs,key=lambda r:(r[0],r[1]));p=m.predict(x)
  candidates[name]=p;support[name]=contexts;parameters[name]=sum(v.size for v in m.p.values())
 result={}
 for k in range(c):
  s=select[g[select]==k];cal_k=cal[g[cal]==k];t=test[g[test]==k];base=(candidates["mean"][s]-observed[s])**2
  errs={name:float(np.sqrt(np.mean((p[s]-observed[s])**2)))for name,p in candidates.items()if k in support[name]}
  winner=min(errs,key=lambda z:(errs[z],z));mean=errs["mean"]
  delta=(candidates[winner][s]-observed[s])**2-base
  boot=np.random.default_rng(seed*101+k).integers(0,len(s),(200,len(s)))
  upper=float(np.quantile(delta[boot].mean(1),.95))
  admitted=winner!="mean" and errs[winner]<=.9*mean and upper<0
  chosen=winner if admitted else"mean"
  # Source-different selection and calibration, no reuse of fit or held.
  stats={}
  for name in ("mean","separate","global",chosen):
   p=candidates[name];h=quantile(np.abs(p[cal_k]-observed[cal_k]));pred=p[t];y=observed[t];q=interval_class(pred,h,[0]);qf=interval_class(pred,h,[-.65,0,.65])
   stats[name]={"n":len(t),"rmse":float(np.sqrt(np.mean((pred-y)**2))),"cover":float(np.mean(np.abs(pred-y)<=h)),"coarse_forced":int((ordinal(pred,[0])==ordinal(y,[0])).sum()),"fine_forced":int((ordinal(pred,[-.65,0,.65])==ordinal(y,[-.65,0,.65])).sum()),"coarse_accept":int((q>=0).sum()),"coarse_correct":int(((q>=0)&(q==ordinal(y,[0]))).sum()),"fine_accept":int((qf>=0).sum()),"fine_correct":int(((qf>=0)&(qf==ordinal(y,[-.65,0,.65]))).sum())}
  result[str(k)]={"winner":winner,"selected":chosen,"admitted":bool(admitted),"selection_rmse":errs,"bootstrap_upper":upper,"stats":stats,"conditional_accept":stats[chosen]["coarse_accept"]if admitted else 0,"conditional_correct":stats[chosen]["coarse_correct"]if admitted else 0}
 return {"seed":seed,"world":world,"result":result,"parameters":parameters,"wall":time.perf_counter()-time_start,"raw":{"x":x.tolist(),"observed":observed.tolist(),"truth":truth.tolist(),"fit":fit.tolist(),"select":select.tolist(),"cal":cal.tolist(),"test":test.tolist(),"pred":{k:v.tolist()for k,v in candidates.items()}}}
if __name__=="__main__":
 for seed in SEEDS:
  for world in WORLDS:
   r=run(seed,world);fn=f"geometry_w26_{seed}_{world}.json.gz"
   with open(fn,"wb")as raw, gzip.GzipFile(filename="",fileobj=raw,mode="wb",mtime=0,compresslevel=5)as fp:fp.write(json.dumps(r,sort_keys=True,separators=(",",":"),allow_nan=False).encode())
   print(json.dumps({k:v for k,v in r.items()if k!="raw"},sort_keys=True),flush=True)
