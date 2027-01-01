"""Actual source-authored triple relation challenge; metadata-only joint
coverage acquisition. Hidden family routing never supplied to model.
"""
from dataclasses import dataclass
from time import perf_counter
from itertools import product,combinations
from collections import Counter
import numpy as np
from ..hkb.body import KnowledgeBody
from ..purple_hkb_deep_law_jan01.histories import World,SCHEMA
from ..purple_hkb_transfer_prior_jan01.fixture import Bundle,authored,variant,metadata_choose
from ..purple_hkb_active_calibration_jan01.fixture import Address,author
from ..purple_hkb_packed_domains_jan01.domains import DOMAINS,slot
from ..purple_hkb_fast_tape_jan01.gate import TapeGate
from ..purple_hkb_persistent_atlas_jan01.atlas import PersistentAtlas
from ..purple_hkb_mixed_transfer_jan01.fixture import MAPS
from .routes import HIDDEN,ALL,side,descriptor
@dataclass(slots=True)
class TripleBundle(Bundle):
    guard_reserve:list
    support_plan:dict
TRIPLES=tuple(combinations((2,3,4,5),3));PAIRS=tuple(combinations(range(6),2))

def select_partition(pool,n,seed,stratify):
    """Metadata coordinates only. For independent cal/guard, prioritize
    one source per every 4x4x4 predicate triple, then fill missing other
    triple combinations/pairs. No hidden target route/label selection."""
    rng=np.random.default_rng(seed);pool=pool.copy()
    order=rng.permutation(len(pool));order=[pool[int(j)]for j in order]
    chosen=[];levels=Counter();pairs=Counter();triples=Counter()
    def score(v):
        return (sum(triples[(x,tuple(v[k]for k in x))]==0 for x in TRIPLES),
                sum(pairs[(k,j,v[k],v[j])]==0 for k,j in PAIRS),
                sum(levels[(k,v[k])]==0 for k in range(6)),
                -sum(triples[(x,tuple(v[k]for k in x))]for x in TRIPLES),
                -sum(levels[(k,v[k])]for k in range(6)))
    def add(v):
        chosen.append(v);order.remove(v)
        for k,z in enumerate(v):levels[(k,z)]+=1
        for k,j in PAIRS:pairs[(k,j,v[k],v[j])]+=1
        for x in TRIPLES:triples[(x,tuple(v[k]for k in x))]+=1
    if stratify:
        combos=list(product(range(4),repeat=3))
        for j in rng.permutation(len(combos)):
            key=combos[int(j)];can=[v for v in order if tuple(v[k]for k in (2,3,4))==key]
            if can and len(chosen)<n:add(max(can,key=score))
    while len(chosen)<n:
        if not order:raise ValueError("metadata support pool exhausted")
        add(max(order,key=score))
    return chosen,order,{"triple_counts":{str(x):sum(1 for (k,c),n in triples.items()if k==x and n)for x in TRIPLES},"n":len(chosen)}

def build_triple(seed,fa,fb,hidden=HIDDEN[0],mode="structured",enriched=True):
    w=World(seed);ma=variant(w,fa,"related");mb=variant(w,fb,"related");i=0
    f,c,guard=metadata_choose(seed,w.fit+w.cal,(8,16,16));h=w.held;removed=[];meta={}
    if enriched:
        f=[s for s in f if slot(s.cell)!=i];c=[s for s in c if slot(s.cell)!=i];guard=[s for s in guard if slot(s.cell)!=i]
        used={s.cell for s in f+c+guard+h};pool=[tuple(map(int,z))for z in ALL if slot(z)==i and tuple(z)not in used]
        nf,nc,ng=(48,80,80)if enriched=="rich"else(48,64,64)
        # Independent selection-cal and guard get disjoint broad joint
        # support first, fit remaining coordinates. No held targets read.
        for part,n,splitpart,tag,offset in ((c,nc,"validate","cal",1),(guard,ng,"validate","guard",2),(f,nf,"fit","fit",3)):
            chosen,pool,q=select_partition(pool,n,seed+8307+offset,tag!="fit");meta[tag]=q
            for z in chosen:
                a=Address(z,splitpart,f"triple-{tag}-"+"".join(map(str,z)));part.append(author(w,a,DOMAINS[i],"structured"))
    if mode=="guard_hole":
        axes,_=descriptor(hidden);excluded=(0,0,1);removed=[s for s in guard if slot(s.cell)==i and tuple(s.cell[k]for k in axes)==excluded]
        assert removed,"preregistered missing-triple challenge"
        v=side(removed[0].cell,hidden);used={s.cell for s in f+c+guard+h};bad={s.cell for s in removed};guard=[s for s in guard if s.cell not in bad]
        spare=[tuple(map(int,z))for z in ALL if slot(z)==i and tuple(z)not in used and tuple(z[k]for k in axes)!=excluded and side(z,hidden)==v]
        rng=np.random.default_rng(seed+1434);spare=[spare[int(n)]for n in rng.permutation(len(spare))]
        for z in spare[:len(removed)]:
            a=Address(z,"validate","triple-hole-replacement-"+"".join(map(str,z)));guard.append(author(w,a,DOMAINS[i],"structured"))
        assert len(spare)>=len(removed)
    def kind(s):
        d=slot(s.cell)
        if d!=i:return MAPS[0][d]
        if mode=="random":return"random"
        if mode=="fourway":return "A"if (s.cell[2]%2^s.cell[3]%2^s.cell[4]%2^s.cell[5])==0 else"B"
        if mode=="single":return"A"
        return "A"if side(s.cell,hidden)==0 else"B"
    def make(s,part,tag):
        k=kind(s);m=ma if k=="A"else mb if k=="B"else w.oracle_matrices
        return authored(w,s,m,"random"if k=="random"else"related",part,tag)
    f=[make(s,"fit","train")for s in f];c=[make(s,"validate","train")for s in c];guard=[make(s,"validate","guard")for s in guard];held=[make(s,"validate","held")for s in h];reserve=[make(s,"validate","guard-reserve")for s in removed]
    full=f+c+guard+held+reserve;assert len({s.cell for s in full})==len(full)
    t=perf_counter();o=KnowledgeBody(f"triple-target-{seed}",[i for s in f+c for i in s.ids],SCHEMA,deep_limit=4096)
    w.install(o,f,(0,1,2),f"w{seed}-fit");w.install(o,c,(0,1,2),f"w{seed}-cal");PersistentAtlas.attach(o);g=TapeGate(o);build_ms=(perf_counter()-t)*1000
    t=perf_counter();q=KnowledgeBody(f"triple-guard-{seed}",[i for s in guard+reserve for i in s.ids],SCHEMA,deep_limit=4096)
    w.install(q,guard,(0,1,2),f"w{seed}-guard-cal");PersistentAtlas.attach(q);gg=TapeGate(q);guard_ms=(perf_counter()-t)*1000
    w.prefix=KnowledgeBody(f"triple-prefix-{seed}",[i for s in held for i in s.ids],SCHEMA,deep_limit=2048)
    w.truth=KnowledgeBody(f"triple-truth-{seed}",[i for s in held for i in s.ids],SCHEMA,deep_limit=2048)
    w.install(w.prefix,held,(0,1),f"w{seed}-held-prefix");w.install(w.truth,held,(2,),f"w{seed}-held-truth");w.held=held
    return TripleBundle(w,g,f,c,held,gg,guard,build_ms,guard_ms,tuple(sorted(g.tape._groups)),reserve,meta)
