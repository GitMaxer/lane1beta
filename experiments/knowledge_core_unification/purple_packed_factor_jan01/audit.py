"""Independent exact Python Gram/rank and packed quantization proof audit.
Benchmark-only layout/digest metadata, no retained original factor/M values.
"""
from hashlib import sha256
from time import perf_counter_ns
from ..hkb.contract import require
from ..purple_integer_residual_jan01.decoder import Layout
from ..purple_shared_basis_jan01.codec import Slot
from ..purple_compact_walsh_jan01.walsh import PairCache
from ..purple_krylov_residual_jan01.rank_audit import full_rank_mod,PRIMES
from ..purple_incremental_factor_jan01.factor import full
from ..purple_derived_gram_jan01.gram import gram_digest
from ..purple_hkb_compact_issuance_jan01.accounting import heap
from .factor import Packed,pack

def witness(z,kind):
    require(type(z)is Packed and z.intact(),'current packed geometry witness');l=z.layout;ss=[]
    for key,c in zip(l.keys,l.cols(),strict=True):
        c=c.reshape(-1,3)[:,0];facets=(c//2 if l.width==512 else c)//3;mask=sum(1<<int(i)for i in facets);ss.append(Slot(key,mask,'0'*64))
    require(Layout.from_slots(tuple(ss),l.width,l.seed).pin()==l.pin(),'exact packed layout descriptor');return dict(slots=tuple((s.key,s.mask)for s in ss),width=l.width,seed=l.seed,rank=l.r,signature=l.signature,precision=z.precision,gram_sha=z.gram_sha.hex(),parent=z.parent.hex(),lower_sha=sha256(z.lower).hexdigest(),pin=z.pin.hex(),quant_res=z.quant_res,kind=kind)
def verify(records):
    t=perf_counter_ns();rows=[];peak=0;seen=set();reused=0
    for r in records:
        identity=(tuple((tuple(k),m)for k,m in r['slots']),r['width'],r['seed'],r['rank'],r['signature'],r['precision'],r['gram_sha'],r['parent'],r['lower_sha'],r['pin'],r['quant_res'])
        if identity in seen:reused+=1;continue
        seen.add(identity);ss=tuple(Slot(tuple(k),mask,'0'*64)for k,mask in r['slots']);l=Layout.from_slots(ss,r['width'],r['seed']);require(l.signature==r['signature']and l.r==r['rank'],'exact witness layout');G=l.gram(PairCache(0));require(gram_digest(G,l).hex()==r['gram_sha'],'independent current exact Gram digest');prime=next((x for x in PRIMES if full_rank_mod(G,x)),None);require(prime is not None,'independent exact full rank witness');f,b=full(l,G);z=pack(f,b,G,r['precision']);require(z.parent.hex()==r['parent']and sha256(z.lower).hexdigest()==r['lower_sha']and z.pin.hex()==r['pin']and z.quant_res==r['quant_res'],'independent packed factor quantization certificate mismatch');peak=max(peak,8*(8*l.r*l.r+12*len(l.keys)*l.width)+65536);rows.append(dict(signature=l.signature,gram_sha=r['gram_sha'],precision=r['precision'],prime=prime,quant_res=z.quant_res))
    return dict(records=len(records),verified=len(rows)+reused,fresh=len(rows),reused=reused,ms=(perf_counter_ns()-t)/1e6,known_work_peak=peak,observer_log_heap=heap(records),rows=rows)
