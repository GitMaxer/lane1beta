"""Independent exact finite-field full column rank witness, validation panel.
Not used as a shortcut to qualify a source or select decode backend. Full
rank of integer G=B^TB modulo an odd prime implies full real column rank.
The current issued gate already qualifies rank/condition on every changed
page; this independent held panel additionally verifies exact uniqueness.
"""
from time import perf_counter_ns
from math import isqrt
import numpy as np
from ..hkb.contract import require
from ..purple_integer_residual_jan01.decoder import Layout
from ..purple_compact_walsh_jan01.walsh import PairCache
from ..purple_shared_basis_jan01.codec import shape
from ..purple_persistent_shared_jan01.certificate import validate_issue
PRIMES=(4194301,4194287)
require(all(p>2 and p%2 and all(p%d for d in range(3,isqrt(p)+1,2))for p in PRIMES),'exact prime rank witnesses')
def full_rank_mod(G,p):
    require(type(G)is np.ndarray and G.dtype==np.int64 and G.ndim==2 and G.shape[0]==G.shape[1]and 0<len(G)<=512 and p in PRIMES,'bounded integer Gram rank check');a=G%p;n=len(a)
    for i in range(n):
        rows=np.flatnonzero(a[i:,i]);
        if not len(rows):return False
        j=i+int(rows[0]);
        if j!=i:a[[i,j]]=a[[j,i]]
        if i+1<n:
            v=(a[i+1:,i]*pow(int(a[i,i]),-1,p))%p;a[i+1:,i:]=(a[i+1:,i:]-v[:,None]*a[i,None,i:])%p
    return True

def audit_current(x,seen):
    """Independent reference-only audit; no raw source values used.
    `seen` benchmark-only layout memo, never supplied to operational reader.
    """
    validate_issue(x);t=perf_counter_ns();new=reused=peak=0;rows=[]
    for p in x.pages:
        _,_,bits=p.metadata(x.memory.policy)
        if not any(bits):continue
        l=Layout.from_slots(shape(p.slots,bits),p.width,x.memory.policy.seed)
        if l.signature in seen:reused+=1;continue
        G=l.gram(PairCache(0));ok=next((prime for prime in PRIMES if full_rank_mod(G,prime)),None);require(ok is not None,'independent exact full-rank witness absent');seen.add(l.signature);new+=1;peak=max(peak,8*(4*l.r*l.r+12*len(l.keys)*l.width)+4096);rows.append(dict(signature=l.signature,width=l.width,rank=l.r,prime=ok))
    return dict(new=new,reused=reused,known_work_peak=peak,ms=(perf_counter_ns()-t)/1e6,rows=rows)
