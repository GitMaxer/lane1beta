"""Independent exact reference audit of benchmark-only geometry witnesses.
Not read by operational cache; no source fields or numeric answer values.
"""
from time import perf_counter_ns
from ..hkb.contract import require
from ..purple_integer_residual_jan01.decoder import Layout
from ..purple_shared_basis_jan01.codec import Slot
from ..purple_compact_walsh_jan01.walsh import PairCache
from ..purple_krylov_residual_jan01.rank_audit import full_rank_mod,PRIMES
from ..purple_hkb_compact_issuance_jan01.accounting import heap
from .gram import gram_digest

def witness(ss,l,z):return dict(slots=tuple((s.key,s.mask)for s in ss),width=l.width,seed=l.seed,rank=l.r,signature=l.signature,gram_sha=z.gram_sha.hex(),prior_sha=z.parent.hex())
def verify(records):
    t=perf_counter_ns();rows=[];peak=0
    for r in records:
        ss=tuple(Slot(tuple(k),mask,'0'*64)for k,mask in r['slots']);l=Layout.from_slots(ss,r['width'],r['seed']);require(l.signature==r['signature']and l.r==r['rank'],'independent witness layout');G=l.gram(PairCache(0));require(gram_digest(G,l).hex()==r['gram_sha'],'independent full exact Gram digest mismatch');p=next((x for x in PRIMES if full_rank_mod(G,x)),None);require(p is not None,'independent exact full rank absent');peak=max(peak,8*(4*l.r*l.r+12*len(l.keys)*l.width)+4096);rows.append(dict(signature=l.signature,gram_sha=r['gram_sha'],prime=p,rank=l.r,width=l.width))
    return dict(records=len(records),verified=len(rows),ms=(perf_counter_ns()-t)/1e6,known_work_peak=peak,observer_log_heap=heap(records),rows=rows)
