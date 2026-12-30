"""Chronological sparse bridge lifecycle with independent source-group calibration."""
import argparse,hashlib,json,math,time
from pathlib import Path
import numpy as np
SEEDS=(3481,3491,3511); WIDTH=(20,14,10,8,12); CUT=np.cumsum((0,)+WIDTH); D=sum(WIDTH); BUDGET=432; RIDGE=.03
BLOCKS=tuple(slice(CUT[i],CUT[i+1])for i in range(len(WIDTH)))
EDGES=tuple((i,j)for j in range(1,len(WIDTH))for i in range(len(WIDTH))if i!=j)
MODES=('local','static','adaptive','norm_sham','dense_rank','dense_full')
SCHEDULE=(0,0,1,1,0,1,1,0,1,0)
def req(v,m):
 if not v:raise RuntimeError(m)
def sha(x):return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
def rng(seed,*parts):return np.random.default_rng(np.random.SeedSequence([seed,*parts]))
def cost(edge):i,j=edge;return WIDTH[i]*WIDTH[j]
def ridge(x,y):return np.linalg.solve(x.T@x+RIDGE*np.eye(x.shape[1]),x.T@y)
def local_base(x,y):
 w=np.zeros((D,D));w[BLOCKS[0],BLOCKS[0]]=np.eye(WIDTH[0])
 for j in range(1,len(WIDTH)):w[BLOCKS[j],BLOCKS[j]]=ridge(x[:,BLOCKS[j]],y[:,BLOCKS[j]])
 return w
def truth(seed,ctx,revision,random_world=False):
 g=rng(seed,100,ctx);w=np.zeros((D,D));w[BLOCKS[0],BLOCKS[0]]=np.eye(WIDTH[0])
 for j in range(1,len(WIDTH)):
  d=WIDTH[j];q,r=np.linalg.qr(g.normal(size=(d,d)));w[BLOCKS[j],BLOCKS[j]]=q*np.sign(np.diag(r))
 if random_world:return w,()
 edges=((0,2),(4,3)) if ctx==0 else ((1,3),(3,2)) if revision==0 else ((4,1),(2,3))
 ge=rng(seed,110,ctx,revision)
 for i,j in edges:
  m=ge.normal(size=(WIDTH[i],WIDTH[j]));m*=.75/math.sqrt(WIDTH[i]);w[BLOCKS[i],BLOCKS[j]]=m
 return w,edges
def observed(seed,ctx,revision,epoch,split,n,random_world=False):
 g=rng(seed,200,ctx,epoch,split);groups=tuple(f'{seed}/{ctx}/{epoch}/{split}/{i}'for i in range(n)for _ in range(4))
 x=(g.normal(size=(n,1,D))*.5+g.normal(size=(n,4,D))*.866).reshape(-1,D)
 w,_=truth(seed,ctx,revision,random_world);y=x@w
 if random_world:y[:,CUT[1]:]=g.normal(size=y[:,CUT[1]:].shape)
 else:y[:,CUT[1]:]+=.035*g.normal(size=y[:,CUT[1]:].shape)
 y[:,:CUT[1]]=x[:,:CUT[1]]
 return x,y,groups
def err(x,y,w):return float(np.sqrt(np.mean((x[:,CUT[1]:]@w[CUT[1]:,CUT[1]:]+x[:,:CUT[1]]@w[:CUT[1],CUT[1]:]-y[:,CUT[1]:])**2)))
def refit(x,y,edges):
 w=np.zeros((D,D));w[BLOCKS[0],BLOCKS[0]]=np.eye(WIDTH[0])
 for j in range(1,len(WIDTH)):
  src=[j]+sorted(i for i,k in edges if k==j)
  cols=np.concatenate([np.arange(CUT[i],CUT[i+1])for i in src]);f=ridge(x[:,cols],y[:,BLOCKS[j]])
  a=0
  for i in src:w[BLOCKS[i],BLOCKS[j]]=f[a:a+WIDTH[i]];a+=WIDTH[i]
 return w
def evidence(x,y,cx,cy,base):
 residual=y-x@base;cr=cy-cx@base;out={}
 for i,j in EDGES:
  m=ridge(x[:,BLOCKS[i]],residual[:,BLOCKS[j]])
  b=cr[:,BLOCKS[j]];pr=cx[:,BLOCKS[i]]@m
  mse0=float(np.mean(b*b));mse1=float(np.mean((b-pr)**2))
  out[(i,j)]=(mse0-mse1,mse0)
 return out
def eligible(e):
 return e[0]>.005 and e[0]>0.05*e[1]
def choose(edges,ev):
 out=[];used=0
 for edge in sorted(edges,key=lambda k:(-(ev[k][0]/cost(k)),k)):
  if used+cost(edge)<=BUDGET:
   out.append(edge);used+=cost(edge)
 return tuple(sorted(out))
class Bank:
 def __init__(self):self.active=();self.good=collections_counter();self.bad=collections_counter();self.static=None;self.history=[]
 def step(self,ev):
  before=self.active
  for edge in EDGES:
   good=eligible(ev[edge]);self.good[edge]=self.good[edge]+1 if good else 0;self.bad[edge]=0 if good else self.bad[edge]+1
  if self.static is None:self.static=choose([e for e in EDGES if eligible(ev[e])],ev)
  candidates=set(e for e in self.active if self.bad[e]<2)|{e for e in EDGES if self.good[e]>=2}
  self.active=choose(candidates,ev)
  self.history.append(dict(admitted=[list(e)for e in set(self.active)-set(before)],retired=[list(e)for e in set(before)-set(self.active)]))
  return self.active
def collections_counter():
 return {e:0 for e in EDGES}
def models(seed,ctx,epoch,x,y,cx,cy,bank):
 base=local_base(x,y);ev=evidence(x,y,cx,cy,base);edges=bank.step(ev)
 sparse=refit(x,y,edges);fixed=refit(x,y,bank.static);sham=sparse.copy();g=rng(seed,300,ctx,epoch)
 for i,j in edges:
  m=sparse[BLOCKS[i],BLOCKS[j]];f=m.reshape(-1);perm=g.permutation(len(f));sham[BLOCKS[i],BLOCKS[j]]=f[perm].reshape(m.shape)
  req(np.isclose(np.linalg.norm(m),np.linalg.norm(sham[BLOCKS[i],BLOCKS[j]]),atol=1e-12),'exact matched edge norm')
 # Dense residual rank‑limited to same coefficient ceiling; unrestricted dense oracle reference.
 target=y[:,CUT[1]:]-(x@base)[:,CUT[1]:];dense=ridge(x,target);u,s,v=np.linalg.svd(dense,full_matrices=False);rank=int(BUDGET//(D+D-int(CUT[1])))
 low=(u[:,:rank]*s[:rank])@v[:rank];rankw=base.copy();rankw[:,CUT[1]:]+=low
 full=base.copy();full[:,CUT[1]:]=ridge(x,y[:,CUT[1]:])
 out={'local':(base,0,()),'static':(fixed,sum(map(cost,bank.static)),bank.static),'adaptive':(sparse,sum(map(cost,edges)),edges),'norm_sham':(sham,sum(map(cost,edges)),edges),'dense_rank':(rankw,rank*(D+D-int(CUT[1])),()),'dense_full':(full,D*(D-int(CUT[1])),())}
 for k,(w,n,e) in out.items():
  req(np.array_equal(w[:,BLOCKS[0]],base[:,BLOCKS[0]]),'identity target immutable')
  if k!='dense_full':req(n<=BUDGET,'bridge budget cap')
 return out,ev
def predict(stored,ctx,mode,x):
 req(type(ctx)is int and ctx in stored,'unknown context: no chart authority')
 return x@stored[ctx][mode][0]
def run(seed,random_world=False):
 banks={};stored={};revision={0:0,1:0};seen={0:0,1:0};records=[];split_groups=set()
 for ep,ctx in enumerate(SCHEDULE):
  seen[ctx]+=1;revision[ctx]=int(ctx==1 and seen[ctx]>=3)
  rev=revision[ctx];data=[observed(seed,ctx,rev,ep,s,n,random_world)for s,n in enumerate((28,16,24))]
  for _,_,g in data:
   req(not split_groups.intersection(g),'disjoint source groups');split_groups.update(g)
  (x,y,_),(cx,cy,_),(tx,ty,_)=data
  bank=banks.setdefault(ctx,Bank());start=time.perf_counter();mods,ev=models(seed,ctx,ep,x,y,cx,cy,bank);dt=time.perf_counter()-start;stored[ctx]=mods
  wt,te=truth(seed,ctx,rev,random_world);te=set(te); result={}
  for k,(w,n,e) in mods.items():
   res=err(tx,ty,w); ce=err(cx,cy,w)
   other=1-ctx;old=None
   if other in stored:
    # independent evaluation source group, distinct from training/calibration/held.
    ox,oy,og=observed(seed,other,revision[other],ep,3,24,random_world)
    old=float(np.sqrt(np.mean((predict(stored,other,k,ox)[:,CUT[1]:]-oy[:,CUT[1]:])**2)))
   result[k]=dict(held_rmse=res,cal_rmse=ce,qualified_on_cal=bool(ce<=.15),inactive_held_rmse=old,coefficients=n,edges=[list(z)for z in e],truth_hits=len(set(e)&te),false_edges=len(set(e)-te),chart_sha=sha(w),identity_exact=bool(np.array_equal((tx@w)[:,:CUT[1]],tx[:,:CUT[1]])))
  re=dict(epoch=ep,context=ctx,revision=rev,fit_sha=sha(x),cal_sha=sha(cx),held_sha=sha(tx),truth_edges=[list(e)for e in sorted(te)],events=bank.history[-1],fit_seconds=dt,models=result)
  records.append(re)
 return dict(seed=seed,random_world=random_world,source_disjoint=True,records=records)
def main():
 p=argparse.ArgumentParser();p.add_argument('--out',required=True,type=Path);a=p.parse_args()
 rows=[run(s,w)for s in SEEDS for w in (False,True)]
 a.out.write_text(json.dumps(dict(widths=WIDTH,budget=BUDGET,schedule=SCHEDULE,detached=True,rows=rows),indent=2,allow_nan=False))
if __name__=='__main__':main()
