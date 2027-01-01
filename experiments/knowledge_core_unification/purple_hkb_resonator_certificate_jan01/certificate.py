"""Bounded RAM exhaustive certificate behind any recurrent proposal.

Relational factors have ordered roles. Return nearest two hypotheses,
never a source fact, and abstain if a computational cap prevents examination
of any competing hypothesis. RAM budget covers explicit numeric workspace,
not interpreter/BLAS allocator overhead or codebooks.
"""
from dataclasses import dataclass
from math import prod
import numpy as np

@dataclass(frozen=True)
class Certificate:
    status: str
    top: tuple
    scores: tuple
    examined: int
    total: int
    workspace_bytes: int

def solve(books, signal, *, workspace=65536, max_pairs=500000,
          fixed=None, floor=.5, margin=.15):
    if not books or len(books)<2 or any(b.ndim!=2 or len(b)==0 for b in books):
        raise ValueError("invalid books")
    d=books[0].shape[1]
    if d not in (256,512) or any(b.shape[1]!=d or not np.isin(b,[-1.,1.]).all() for b in books):
        raise ValueError("must be bipolar 256D/512D")
    q=np.asarray(signal,dtype=np.float64)
    if q.shape!=(d,) or not np.isfinite(q).all():
        raise ValueError("invalid signal")
    if workspace<1024 or max_pairs<1 or floor<0 or margin<0:
        raise ValueError("invalid policy")
    fixed=dict(fixed or {})
    if any(type(j) is not int or j not in range(len(books)) or type(k) is not int or k not in range(len(books[j])) for j,k in fixed.items()):
        raise ValueError("invalid role constraint")
    norm=float(np.linalg.norm(q))
    if not norm:
        return Certificate('empty',(),(),0,0,0)
    scale=1./(norm*np.sqrt(d))
    integer=bool(np.all(q==np.rint(q)) and np.abs(q).max()*d <32767)
    dtype=np.int16 if integer else np.float64
    q=q.astype(dtype) if integer else q*scale
    itemsize=np.dtype(dtype).itemsize
    axes=tuple(i for i in range(len(books)) if i not in fixed)
    for j,k in fixed.items(): q*=books[j][k].astype(dtype,copy=False)
    dims=tuple(len(books[i]) for i in axes)
    total=prod(dims)
    # Any unexamined candidate invalidates a uniqueness claim.
    if total>max_pairs:
        return Certificate('refuse_budget',(),(),0,total,0)
    if len(axes)<2:
        groups=(axes,())
    else:
        split=min(range(1,len(axes)), key=lambda n: abs(prod(dims[:n])-prod(dims[n:])))
        groups=(axes[:split],axes[split:])
    sizes=tuple(prod(len(books[i]) for i in g) for g in groups)
    # Conservative reserve includes product buffers, row temporary, q,
    # score matrix and index vectors. One block length selected up front.
    block=1
    while block<max(sizes):
        test=block+1
        if itemsize*(2*test*d+test*test+6*d+8*test)+8*d>workspace:break
        block=test
    peak=itemsize*(2*block*d+block*block+6*d+8*block)+8*d
    if peak>workspace:
        return Certificate('refuse_workspace',(),(),0,total,0)
    def key_at(group,idx):
        values=[]
        for i in reversed(group):
            idx,k=divmod(idx,len(books[i]));values.append(k)
        return tuple(reversed(values))
    def matrix(group,start,n):
        out=np.ones((n,d),dtype=dtype)
        for row in range(n):
            for i,k in zip(group,key_at(group,start+row)):
                out[row]*=books[i][k].astype(dtype,copy=False)
        return out
    def merge(a,b):
        values=dict(fixed)
        values.update(zip(groups[0],key_at(groups[0],a)))
        values.update(zip(groups[1],key_at(groups[1],b)))
        return tuple(values[i] for i in range(len(books)))
    best=[]
    examined=0
    for a in range(0,sizes[0],block):
        A=matrix(groups[0],a,min(block,sizes[0]-a)); A*=q
        for b in range(0,sizes[1],block):
            B=matrix(groups[1],b,min(block,sizes[1]-b))
            S=A@B.T
            # Find top two for this block, then retain top two globally.
            flat=S.reshape(-1)
            i=int(np.argmax(flat)); v=float(flat[i]); flat[i]=np.iinfo(dtype).min if integer else -np.inf
            j=int(np.argmax(flat)); w=float(flat[j])
            if integer: v*=scale; w*=scale
            best.append((v,merge(a+i//S.shape[1],b+i%S.shape[1])))
            if flat.size>1 and np.isfinite(w):best.append((w,merge(a+j//S.shape[1],b+j%S.shape[1])))
            best=sorted(best,key=lambda row:(-row[0],row[1]))[:2]
            examined+=S.size
    scores=tuple(v for v,k in best); top=tuple(k for v,k in best)
    # Use conservative numerical slack; near-boundary proposals are uncertain.
    status='refuse_low_similarity' if scores[0]<floor+1e-10 else ('ambiguous' if len(scores)>1 and scores[0]-scores[1]<margin+1e-10 else 'certified_proposal')
    return Certificate(status,top,scores,examined,total,peak)
