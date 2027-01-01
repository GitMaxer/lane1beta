"""Amortized projection-bank transaction: validate the entire immutable
source/physical authority before and after the batch. Convert to private
read-only arrays once; no mutable table or partial unverified result escapes.
Not a persistent unchecked cache or a change to native runtime."""
import numpy as np
from .authority import issued
from .wave23_actual_path_geometry import require
from .wave23_walsh_batch import PathProjectionBank,combine

def project_sequences(B,bundles,*,source_pin,physical_owner,angle=.22):
    def current():
        return (type(B)is PathProjectionBank and issued(B) and
                (B.sid,B.physical_owner)==(source_pin,physical_owner))
    require(current(),'current immutable physical/source projection bank')
    require(type(bundles)is tuple and 1<=len(bundles)<=1024 and sum(len(q)for q in bundles)<=131072,'bounded atomic path bundle')
    rows=B.rows;index={r[0]:i for i,r in enumerate(rows)}
    A=np.asarray([r[2]for r in rows]);L=np.asarray([r[3]for r in rows]);R=np.asarray([r[4]for r in rows])
    A.setflags(write=False);L.setflags(write=False);R.setflags(write=False)
    sizes=[];all_i=[];all_j=[]
    for P in bundles:
        require(type(P)is tuple and bool(P),'nonempty path bundle')
        for i,j in P:
            require(type(i)is int and type(j)is int and i!=j and i in index and j in index,'exact certified distinct operands')
            all_i.append(index[i]);all_j.append(index[j])
        sizes.append(len(P))
    i=np.asarray(all_i,dtype=int);j=np.asarray(all_j,dtype=int)
    out=combine(A[i],A[j],L[i]*R[j]-L[j]*R[i],angle)
    require(current() and B.rows==rows,'same current source/physical authority throughout atomic operation')
    # Split views point only to newly produced output, not the private bank.
    return tuple(np.split(out,np.cumsum(sizes)[:-1]))
