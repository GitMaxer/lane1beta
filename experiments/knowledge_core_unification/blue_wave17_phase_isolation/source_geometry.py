"""Source-local discrimination vs phase-energy in a fixed rank-half budget.

FIT-only actual physical reads, observed source ID membership, no target IDs.
Optimize each typed block for both phase allocation and excess between-source
variation over repeated-source within noise. Independent CAL groups used only
for geometry checks. No native installation.
"""
import numpy as np
from .learned import BLOCKS,apply,metrics,learn,random_projectors,require

def learn_source(onset,stop,groups,*,balance=1.,blocks=BLOCKS):
 a=np.asarray(onset,float);b=np.asarray(stop,float);groups=tuple(groups);require(a.ndim==2 and b.ndim==2 and a.shape[0]==len(groups) and a.shape[1]==b.shape[1]==sum(blocks) and np.isfinite(a).all()and np.isfinite(b).all(),'typed observed source rows')
 require(type(balance)in (int,float)and 0<=balance<=2,'declared source contrast balance');keys=tuple(sorted(set(groups)));require(len(keys)>=3 and all(groups.count(g)>=2 for g in keys),'independent source repeats')
 offset=0;ps=[]
 for dim in blocks:
  x=a[:,offset:offset+dim];y=b[:,offset:offset+dim];offset+=dim;base=x.T@x/len(x)-y.T@y/len(y)
  centered=[];within=[]
  for g in keys:
   v=x[[i for i,k in enumerate(groups)if k==g]];mu=v.mean(0);centered.append(mu);within.append((v-mu).T@(v-mu)/len(v))
  means=np.asarray(centered);D=means-means.mean(0);between=D.T@D/len(means);W=sum(within)/len(within);contrast=between-W
  n=np.linalg.norm(contrast);scale=np.linalg.norm(base);matrix=base+balance*(contrast*scale/n if n>1e-12 else 0.)
  v,U=np.linalg.eigh(matrix);Q=U[:,-dim//2:];P=Q@Q.T;require(np.max(abs(P@P-P))<1e-9,'symmetric rank projector');ps.append(P)
 return tuple(ps)

def source_metrics(onset,groups,ps):
 a=np.asarray(onset,float);g=tuple(groups);z=apply(a,ps,True);keys=sorted(set(g));same=[];other=[];same_raw=[];other_raw=[]
 for i in range(len(z)):
  for j in range(i):
   x=float(np.linalg.norm(z[i]-z[j]));y=float(np.linalg.norm(a[i]-a[j]));(same if g[i]==g[j]else other).append(x);(same_raw if g[i]==g[j]else other_raw).append(y)
 ratios=lambda a,b:float(np.mean(a)/(np.mean(b)+1e-12))
 # Leave-one-repeat prototype among these independent CAL source groups;
 # it is a geometric test on known membership, not semantic target retrieval.
 correct=0
 for i in range(len(z)):
  centers=[]
  for k in keys:centers.append(z[[j for j in range(len(z))if g[j]==k and j!=i]].mean(0))
  d=np.linalg.norm(np.stack(centers)-z[i],axis=1);correct+=int(keys[int(d.argmin())]==g[i])
 return dict(source_correct=correct,total=len(z),between_within_ratio=ratios(other,same),raw_between_within_ratio=ratios(other_raw,same_raw),mean_between=float(np.mean(other)),mean_within=float(np.mean(same)))
