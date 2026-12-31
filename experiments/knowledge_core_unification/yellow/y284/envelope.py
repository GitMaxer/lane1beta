"""Finite-horizon gain interpolation envelopes for a fixed fitted operator."""
from __future__ import annotations
import itertools,math
import numpy as np

def matrices(a,b=None):
    a=np.asarray(a,float)
    if a.ndim!=2 or a.shape[0]!=a.shape[1] or not 1<=len(a)<=1024 or not np.isfinite(a).all():raise ValueError('finite square matrix')
    if b is None:return a
    b=np.asarray(b,float)
    if b.shape!=a.shape or not np.isfinite(b).all():raise ValueError('same finite matrix shape')
    return a,b

def bernstein_power(a,b,h):
    """Exact-real Bernstein coefficients of ((1-t)A+t B)^h, including ordered products.

    C[h,j]=(h-j)/h*C[h-1,j]A+j/h*C[h-1,j-1]B.
    No commutativity assumed. Float64 implementation is numerical, not interval arithmetic.
    """
    a,b=matrices(a,b)
    if type(h) is not int or not 0<=h<=32:raise ValueError('bounded horizon')
    c=[np.eye(len(a))]
    for k in range(1,h+1):
        next=[]
        for j in range(k+1):
            v=np.zeros_like(a)
            if j<k:v+=(k-j)/k*(c[j]@a)
            if j>0:v+=j/k*(c[j-1]@b)
            next.append(v)
        c=next
    if not all(np.isfinite(v).all() for v in c):raise ValueError('overflow')
    return c

def evaluate(c,t):
    if not 0<=t<=1:raise ValueError('parameter')
    x=list(c)
    while len(x)>1:x=[(1-t)*a+t*b for a,b in zip(x,x[1:])]
    return x[0]

def split(c,t=.5):
    if not 0<t<1:raise ValueError('subdivision')
    q=list(c);left=[q[0]];right=[q[-1]]
    while len(q)>1:
        q=[(1-t)*a+t*b for a,b in zip(q,q[1:])]
        left.append(q[0]);right.append(q[-1])
    return left,right[::-1]

def norm(x):return float(np.linalg.norm(x,2))
def constant_bound(a,b,h,depth=4):
    """Convex-hull bound on constant gain across interval, subdivided."""
    if type(depth) is not int or not 0<=depth<=10:raise ValueError('bounded subdivision')
    c=bernstein_power(a,b,h);work=[c];u0=max(map(norm,c));lower=max(norm(c[0]),norm(c[-1]));bounds=[u0]
    for _ in range(depth):
        work=[z for q in work for z in split(q)]
        lower=max(lower,max(max(norm(q[0]),norm(q[-1])) for q in work))
        bounds.append(max(max(map(norm,q)) for q in work))
    # Lower is from evaluated endpoints, upper from coefficient convex hull.
    return dict(horizon=h,upper=bounds[-1],lower=lower,initial_upper=u0,upper_by_depth=bounds,leaf_intervals=len(work))

def varying_bound(anchors,h):
    """Exact-real maximum over independently varying convex-hull coefficients.

    Products are multi-affine and the spectral norm is convex; maximum equals
    maximum endpoint product. Enumeration only for short bounded horizon.
    """
    a=[matrices(v) for v in anchors]
    if not a or any(v.shape!=a[0].shape for v in a) or len(a)>8 or type(h) is not int or not 0<=h<=8 or len(a)**h>65536:raise ValueError('bounded corner count')
    best=-1.;witness=None
    for indices in itertools.product(range(len(a)),repeat=h):
        p=np.eye(len(a[0]))
        for i in indices:p=p@a[i]
        n=norm(p)
        if n>best:best=n;witness=list(indices)
    return dict(horizon=h,upper=best,corner_witness=witness,corners=len(a)**h)
