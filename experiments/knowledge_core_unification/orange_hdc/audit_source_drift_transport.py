import json,sys,hashlib
from pathlib import Path
import numpy as np
from audit_frozen_projector_drift import records,cos
def transport(X,Y,fit,ridge):
    _,sv,V=np.linalg.svd(np.vstack([X[fit],Y[fit]]),full_matrices=False);rank=int(sum(sv>1e-10));Q=V[:rank].T
    C=(Y[fit]@Q).T@(X[fit]@Q)
    if ridge:
        scale=float(np.linalg.svd(C,compute_uv=False).sum()/rank);C=C+.1*scale*np.eye(rank)
    U,_,Vt=np.linalg.svd(C,full_matrices=True);R=U@Vt
    assert np.max(np.abs(R.T@R-np.eye(rank)))<1e-10
    z=Y+((Y@Q)@(R-np.eye(rank)))@Q.T
    assert np.max(np.abs(np.linalg.norm(z,axis=1)-np.linalg.norm(Y,axis=1)))<1e-10
    return z,rank
def run(path):
    raw,x,a,ids,X,Y,train,groups,o=records(path);ref={}
    for s in ids:
        if s in train:
            g=groups[s];ref.setdefault(g,[]).append(X[ids.index(s)])
    ref={g:np.mean(v,axis=0)for g,v in ref.items()};out=[]
    for name in ('all_train','old_only_train'):
        fit=[i for i,s in enumerate(ids)if s in train and (name=='all_train'or s in x['A'])]
        z0,r=transport(X,Y,fit,False);z1,_=transport(X,Y,fit,True);z2=Y.copy()
        for g in set(groups[ids[i]]for i in fit):
            rows=[i for i in fit if groups[ids[i]]==g];d=X[rows].mean(axis=0)-Y[rows].mean(axis=0)
            for i,s in enumerate(ids):
                if groups[s]!=g:continue
                v=Y[i]+d;norm=np.linalg.norm(v)
                if norm:z2[i]=v*np.linalg.norm(Y[i])/norm
        for method,Z in [('identity',Y),('orthogonal',z0),('ridge',z1),('source_local_control',z2)]:
            for i,s in enumerate(ids):
                gs=groups[s];m={k:cos(Z[i],v)for k,v in ref.items()};target=m[gs];rival=max(v for k,v in m.items()if k!=gs)
                out.append(dict(fit=name,method=method,source=s,train=s in train,used_to_fit=i in fit,old=s in x['A']+x['AH'],rank=r,reference_cosine=cos(Z[i],X[i]),delta_l2=float(np.linalg.norm(Z[i]-X[i])),nearest_source_correct=target>rival,source_cosine_margin=target-rival,norm_change=float(np.linalg.norm(Z[i])-np.linalg.norm(Y[i]))))
    return dict(status='complete',source_sha=hashlib.sha256(raw).hexdigest(),rows=out,no_native_output=True)
if __name__=='__main__':Path(sys.argv[2]).write_text(json.dumps(run(Path(sys.argv[1])),indent=2)+'\n')
