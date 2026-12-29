"""Small detached context-conditioned relational coordinate model."""
import numpy as np
class Geometry:
 def __init__(self,n=32,nctx=4,rank=3,mode="contextual",seed=0):
  if mode not in ("contextual","separate","shared","additive") or not 1<=rank<=8:raise ValueError("model")
  self.mode=mode;self.n=n;self.c=nctx;self.rank=rank;r=np.random.default_rng(seed)
  self.p={"base":np.zeros(nctx),"a":np.zeros((nctx,n)),"b":np.zeros((nctx,n))}
  if mode=="contextual":self.p.update(U=r.normal(0,.35,(n,rank)),V=r.normal(0,.35,(n,rank)),C=r.normal(1,.15,(nctx,rank)))
  elif mode=="separate":self.p.update(U=r.normal(0,.35,(nctx,n,rank)),V=r.normal(0,.35,(nctx,n,rank)))
  elif mode=="shared":self.p.update(U=r.normal(0,.35,(n,rank)),V=r.normal(0,.35,(n,rank)))
 def validate(self,x):
  a=np.asarray(x)
  if a.ndim!=2 or a.shape[1]!=3 or a.dtype.kind not in 'iu' or np.any(a<0)or np.any(a[:,:2]>=self.n)or np.any(a[:,2]>=self.c):raise ValueError("unobserved coordinate domain")
  return a.T
 def predict(self,x):
  a,b,c=self.validate(x);p=self.p;y=p["base"][c]+p["a"][c,a]+p["b"][c,b]
  if self.mode=="separate":y+=np.sum(p["U"][c,a]*p["V"][c,b],axis=1)
  elif self.mode=="shared":y+=np.sum(p["U"][a]*p["V"][b],axis=1)
  elif self.mode=="contextual":y+=np.sum(p["U"][a]*p["V"][b]*p["C"][c],axis=1)
  return y
 def lossgrad(self,x,y,reg=.001):
  a,b,c=self.validate(x);p=self.p;d=self.predict(x)-y;g={k:reg*v.copy()for k,v in p.items()};d=d/len(y)
  np.add.at(g["base"],c,d);np.add.at(g["a"],(c,a),d);np.add.at(g["b"],(c,b),d)
  if self.mode=="separate":
   np.add.at(g["U"],(c,a),d[:,None]*p["V"][c,b]);np.add.at(g["V"],(c,b),d[:,None]*p["U"][c,a])
  elif self.mode=="shared":
   np.add.at(g["U"],a,d[:,None]*p["V"][b]);np.add.at(g["V"],b,d[:,None]*p["U"][a])
  elif self.mode=="contextual":
   np.add.at(g["U"],a,d[:,None]*p["V"][b]*p["C"][c]);np.add.at(g["V"],b,d[:,None]*p["U"][a]*p["C"][c]);np.add.at(g["C"],c,d[:,None]*p["U"][a]*p["V"][b])
  return .5*np.mean((d*len(y))**2)+.5*reg*sum(np.sum(z*z)for z in p.values()),g
 def fit(self,x,y,epochs=350,reg=.001):
  # Scale regularization with parameter count; fixed across methods.
  reg=reg/self.n
  m={k:np.zeros_like(v)for k,v in self.p.items()};v={k:np.zeros_like(w)for k,w in self.p.items()}
  for i in range(1,epochs+1):
   loss,g=self.lossgrad(x,y,reg)
   for k in self.p:
    m[k]=.9*m[k]+.1*g[k];v[k]=.999*v[k]+.001*g[k]**2
    self.p[k]-=.035*(m[k]/(1-.9**i))/(np.sqrt(v[k]/(1-.999**i))+1e-8)
  return self.lossgrad(x,y,reg)[0]
 def safe_predict(self,x):
  a=np.asarray(x)
  if a.ndim!=2 or a.shape[1]!=3 or a.dtype.kind not in "iu":raise ValueError("invalid input")
  mask=(a>=0).all(1)&(a[:,:2]<self.n).all(1)&(a[:,2]<self.c)
  out=np.full(len(a),np.nan);out[mask]=self.predict(a[mask]);return out,mask

def quantile(residual,alpha=.1):
 r=np.sort(np.asarray(residual));i=int(np.ceil((len(r)+1)*(1-alpha)))-1
 return float(r[i])if 0<=i<len(r)else float("inf")
def ordinal(y,edges):
 return np.searchsorted(edges,y,side="right")
def interval_class(p,half,edges):
 lo=ordinal(p-half,edges);hi=ordinal(p+half,edges)
 return np.where(lo==hi,lo,-1)
