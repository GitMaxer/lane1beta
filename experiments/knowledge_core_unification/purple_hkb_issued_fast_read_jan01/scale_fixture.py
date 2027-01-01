"""Larger fixed source-qualified metadata-only phase split workload.
Equal source data and evaluation worlds for classic/fast.
"""
from time import perf_counter
import numpy as np
from ..hkb.body import KnowledgeBody
from ..purple_hkb_deep_law_jan01.histories import World,SCHEMA
from ..purple_hkb_transfer_prior_jan01.fixture import Bundle,authored,variant
from ..purple_hkb_active_calibration_jan01.fixture import Address,author
from ..purple_hkb_packed_domains_jan01.domains import DOMAINS,slot
from ..purple_hkb_patch_bank_jan01.bank import ALL
from ..purple_hkb_fast_tape_jan01.gate import TapeGate
from ..purple_hkb_persistent_atlas_jan01.atlas import PersistentAtlas
from ..purple_hkb_mixed_transfer_jan01.fixture import MAPS
from ..purple_hkb_boolean_route_jan01.routes import side
from ..purple_hkb_scope_identifiability_jan01.fixture import PHASE_ROUTE

def build_scale(seed,fa,fb,counts=(32,48,48)):
    w=World(seed);ma=variant(w,fa,"related");mb=variant(w,fb,"related");held=w.held
    used={s.cell for s in held};parts=[[],[],[]]
    rng=np.random.default_rng(seed+88152)
    for i in range(8):
        pool=[tuple(map(int,z))for z in ALL if slot(z)==i and tuple(z)not in used]
        pool=[pool[int(j)]for j in rng.permutation(len(pool))];assert len(pool)>=sum(counts)
        for out,n,part,tag in zip(parts,counts,("fit","validate","validate"),("fit","cal","guard")):
            from collections import Counter
            from itertools import combinations
            axes=tuple(combinations(range(6),2));levels=Counter();seen=set()
            for _ in range(n):
                def score(v):
                    missing=sum(levels[(k,v[k])]==0 for k in range(6))
                    pairs=sum((k,j,v[k],v[j])not in seen for k,j in axes)
                    freq=sum(levels[(k,v[k])]for k in range(6))
                    return missing,pairs,-freq
                z=max(pool,key=score);pool.remove(z);used.add(z)
                for k,v in enumerate(z):levels[(k,v)]+=1
                seen.update((k,j,z[k],z[j])for k,j in axes)
                a=Address(z,part,"scale-"+tag+"-"+"".join(map(str,z)));out.append(author(w,a,DOMAINS[i],"structured"))
    f,c,guard=parts
    def make(s,part,tag):
        i=slot(s.cell);k=("A"if side(s.cell,PHASE_ROUTE)==0 else"B")if i==0 else MAPS[0][i]
        m=ma if k=="A"else mb if k=="B"else w.oracle_matrices
        return authored(w,s,m,"random"if k=="random"else"related",part,tag)
    f=[make(s,"fit","train")for s in f];c=[make(s,"validate","train")for s in c];guard=[make(s,"validate","guard")for s in guard];held=[make(s,"validate","held")for s in held]
    assert len({s.cell for s in f+c+guard+held})==len(f+c+guard+held)
    t=perf_counter();o=KnowledgeBody(f"scale-target-{seed}",[i for s in f+c for i in s.ids],SCHEMA,deep_limit=4096)
    w.install(o,f,(0,1,2),f"w{seed}-fit");w.install(o,c,(0,1,2),f"w{seed}-cal");PersistentAtlas.attach(o);g=TapeGate(o);build_ms=(perf_counter()-t)*1000
    t=perf_counter();q=KnowledgeBody(f"scale-guard-{seed}",[i for s in guard for i in s.ids],SCHEMA,deep_limit=4096)
    w.install(q,guard,(0,1,2),f"w{seed}-guard-cal");PersistentAtlas.attach(q);gg=TapeGate(q);guard_ms=(perf_counter()-t)*1000
    w.prefix=KnowledgeBody(f"scale-prefix-{seed}",[i for s in held for i in s.ids],SCHEMA,deep_limit=2048)
    w.truth=KnowledgeBody(f"scale-truth-{seed}",[i for s in held for i in s.ids],SCHEMA,deep_limit=2048)
    w.install(w.prefix,held,(0,1),f"w{seed}-held-prefix");w.install(w.truth,held,(2,),f"w{seed}-held-truth");w.held=held
    return Bundle(w,g,f,c,held,gg,guard,build_ms,guard_ms,tuple(sorted(g.tape._groups)))
