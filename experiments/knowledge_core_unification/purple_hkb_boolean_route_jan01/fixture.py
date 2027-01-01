"""Actual independent worlds. Hidden heterogeneous subdomain fixture.

Candidates are preregistered; hidden split axis is never provided to model.
Equal source data for fixed and adaptive controls.
"""
from time import perf_counter
from dataclasses import dataclass
import numpy as np
from ..hkb.body import KnowledgeBody
from ..purple_hkb_deep_law_jan01.histories import World,SCHEMA
from ..purple_hkb_transfer_prior_jan01.fixture import Bundle,authored,variant,metadata_choose
from ..purple_hkb_packed_domains_jan01.domains import DOMAINS,slot
from ..purple_hkb_fast_tape_jan01.gate import TapeGate
from ..purple_hkb_persistent_atlas_jan01.atlas import PersistentAtlas
from ..purple_hkb_mixed_transfer_jan01.fixture import MAPS
from .routes import HIDDEN,SINGLE_CODES,side,WHOLE
@dataclass(slots=True)
class GuardBundle(Bundle):
    guard_reserve:list
def build_split(seed,fa,fb,hidden=HIDDEN[0],mode="structured",enriched=True):
    w=World(seed);ma=variant(w,fa,"related");mb=variant(w,fb,"related");i=0
    f,c,guard=metadata_choose(seed,w.fit+w.cal,(8,16,16));h=w.held;removed=[]
    # Extra metadata-only support in challenged domain. Use the complete
    # preregistered candidate pool, no hidden label or held target values.
    if enriched:
        from ..purple_hkb_active_calibration_jan01.fixture import Address,author
        from ..purple_hkb_patch_bank_jan01.bank import ALL
        used={s.cell for s in f+c+guard+h};extra=[tuple(map(int,z))for z in ALL if slot(z)==i and tuple(z)not in used]
        # Independent three-way allocation of additional source addresses;
        # greedy balance coordinate/pair coverage across all candidate axes.
        # The source author is called only after the address is selected.
        rng=np.random.default_rng(seed+837);extra=[extra[int(j)]for j in rng.permutation(len(extra))]
        nf,nc,ng=(40,48,48)if enriched=="balanced" else(24,48,48)if enriched=="rich" else(16,32,32)
        for part,n,splitpart,tag in ((f,nf,"fit","fit"),(c,nc,"validate","cal"),(guard,ng,"validate","guard")):
            prior=[s.cell for s in part if slot(s.cell)==i]
            for _ in range(n):
                def score(v):
                    bal=-sum(sum(x[k]==v[k]for x in prior) for k in range(6))
                    if enriched=="balanced":
                        # Independent metadata-only support planning: at
                        # least 2 observations/pair in fit, 3 in cal/guard
                        # across every varying typed axis, not hidden route.
                        goal=2 if tag=="fit" else 3;axes=(0,2,3,4,5)
                        counts=[sum(x[k]==v[k]and x[j]==v[j]for x in prior)for k in axes for j in axes if k<j]
                        return sum(c<goal for c in counts),sum(max(0,goal-c)for c in counts),bal
                    pairs=sum(not any(x[k]==v[k]and x[j]==v[j]for x in prior)for k in range(6)for j in range(k+1,6))
                    return pairs,bal
                z=max(extra,key=score);extra.remove(z);prior.append(z)
                a=Address(z,splitpart,f"extra-{tag}-"+"".join(map(str,z)))
                part.append(author(w,a,DOMAINS[i],"structured"))
    if mode=="guard_hole":
        # Actual independent guard lacks exactly one allowed joint pair,
        # despite same sample budget and complete marginals. Fixture only:
        # the model is never told excluded pair or hidden route.
        from ..purple_hkb_active_calibration_jan01.fixture import Address,author
        from ..purple_hkb_patch_bank_jan01.bank import ALL
        from .routes import decode
        k,j,_=decode(hidden);excluded=(0,1)
        removed=[s for s in guard if slot(s.cell)==i and (s.cell[k],s.cell[j])==excluded]
        assert removed,"preregistered missing-pair challenge"
        side0=side(removed[0].cell,hidden);used={s.cell for s in f+c+guard+h};bad={s.cell for s in removed}
        guard=[s for s in guard if s.cell not in bad]
        spare=[tuple(map(int,z))for z in ALL if slot(z)==i and tuple(z)not in used and (z[k],z[j])!=excluded and side(z,hidden)==side0]
        rng=np.random.default_rng(seed+1434);spare=[spare[int(n)]for n in rng.permutation(len(spare))]
        for z in spare[:len(removed)]:
            a=Address(z,"validate","hole-replacement-"+"".join(map(str,z)))
            guard.append(author(w,a,DOMAINS[i],"structured"))
        assert len(spare)>=len(removed) and not any(slot(s.cell)==i and (s.cell[k],s.cell[j])==excluded for s in guard)
    def kind(s):
        d=slot(s.cell)
        if d!=i:return MAPS[0][d]
        if mode=="random":return"random"
        if mode=="threeway":return "A"if (s.cell[2]%2 ^ s.cell[3]%2 ^ s.cell[5])==0 else"B"
        if mode=="single":return"A"
        return "A"if side(s.cell,hidden)==0 else"B"
    def make(s,part,tag):
        k=kind(s);m=ma if k=="A"else mb if k=="B"else w.oracle_matrices
        return authored(w,s,m,"random"if k=="random"else"related",part,tag)
    f=[make(s,"fit","train")for s in f];c=[make(s,"validate","train")for s in c];guard=[make(s,"validate","guard")for s in guard];held=[make(s,"validate","held")for s in h];reserve=[make(s,"validate","guard-reserve")for s in removed]
    assert len({s.cell for s in f+c+guard+held+reserve})==len(f+c+guard+held+reserve)
    t=perf_counter();o=KnowledgeBody(f"split-target-{seed}",[i for s in f+c for i in s.ids],SCHEMA,deep_limit=2048)
    w.install(o,f,(0,1,2),f"w{seed}-fit");w.install(o,c,(0,1,2),f"w{seed}-cal");PersistentAtlas.attach(o);g=TapeGate(o);build_ms=(perf_counter()-t)*1000
    t=perf_counter();q=KnowledgeBody(f"split-guard-{seed}",[i for s in guard+reserve for i in s.ids],SCHEMA,deep_limit=2048)
    w.install(q,guard,(0,1,2),f"w{seed}-guard-cal");PersistentAtlas.attach(q);gg=TapeGate(q);guard_ms=(perf_counter()-t)*1000
    w.prefix=KnowledgeBody(f"split-prefix-{seed}",[i for s in held for i in s.ids],SCHEMA,deep_limit=2048)
    w.truth=KnowledgeBody(f"split-truth-{seed}",[i for s in held for i in s.ids],SCHEMA,deep_limit=2048)
    w.install(w.prefix,held,(0,1),f"w{seed}-held-prefix");w.install(w.truth,held,(2,),f"w{seed}-held-truth");w.held=held
    return GuardBundle(w,g,f,c,held,gg,guard,build_ms,guard_ms,tuple(sorted(g.tape._groups)),reserve)
