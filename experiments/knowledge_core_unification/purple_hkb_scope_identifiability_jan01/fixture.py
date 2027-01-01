"""Actual source worlds for scope-rank proof and adversarial biased support."""
from time import perf_counter
from dataclasses import dataclass
import numpy as np
from ..hkb.body import KnowledgeBody
from ..purple_hkb_deep_law_jan01.histories import World,SCHEMA
from ..purple_hkb_transfer_prior_jan01.fixture import Bundle,authored,variant,metadata_choose,family
from ..purple_hkb_active_calibration_jan01.fixture import Address,author
from ..purple_hkb_boolean_route_jan01.fixture import build_split
from ..purple_hkb_boolean_route_jan01.routes import SINGLE_CODES
from ..purple_hkb_mixed_transfer_jan01.fixture import MAPS
from ..purple_hkb_packed_domains_jan01.domains import DOMAINS,slot
from ..purple_hkb_patch_bank_jan01.bank import ALL
from ..purple_hkb_fast_tape_jan01.gate import TapeGate
from ..purple_hkb_persistent_atlas_jan01.atlas import PersistentAtlas
PHASE_ROUTE=SINGLE_CODES[0]
@dataclass(slots=True)
class BiasedBundle(Bundle):
    reserve_fit:list
    reserve_cal:list
    reserve_guard:list
def special_family(seed):
    # Oracle source-author fixture only: phase and later typed predicates
    # produce signed basis permutations. Context varies by source world.
    # Actual learned source prior comes from receipts, never these matrices.
    f=list(family(seed));I=np.eye(2);J=np.array([[0.,-1.],[1.,0.]])
    rng=np.random.default_rng(seed+871)
    for k in (0,2,3,4,5):
        n=len(f[k]);m=[]
        for j in range(n):
            # Parity determines basis direction; extra signs maintain
            # structured family diversity without altering support classes.
            sign=int(rng.choice([-1,1]));m.append(sign*(I if j%2==0 else J))
        f[k]=np.asarray(m)
    return tuple(f)

def diagonal(cell):
    # In true prior oracle only diagonal directions of the 2x2 core for
    # whole phase-half scope. Every single categorical marginal remains
    # represented, but allowed design contains the two off-diagonal rows.
    return (cell[0]%2)==(cell[2]%2^cell[3]%2^cell[4]%2^cell[5])

def build_biased(seed,fa,fb,challenge="diagonal"):
    w=World(seed);ma=variant(w,fa,"related");mb=variant(w,fb,"related");i=0
    f,c,guard=metadata_choose(seed,w.fit+w.cal,(8,16,16));h=w.held
    f=[s for s in f if slot(s.cell)!=i];c=[s for s in c if slot(s.cell)!=i];guard=[s for s in guard if slot(s.cell)!=i]
    used={s.cell for s in f+c+guard+h};pool=[tuple(map(int,z))for z in ALL if slot(z)==i and tuple(z)not in used and (challenge=="phase_fit" or diagonal(z))]
    rng=np.random.default_rng(seed+1551);pool=[pool[int(j)]for j in rng.permutation(len(pool))]
    for part,n,splitpart,tag in ((f,20,"fit","fit"),(c,32,"validate","cal"),(guard,32,"validate","guard")):
        prior=[]
        for _ in range(n):
            def score(v):
                cov=sum(not any(x[k]==v[k]for x in prior)for k in range(6))
                pairs=sum(not any(x[k]==v[k]and x[j]==v[j]for x in prior)for k in range(6)for j in range(k+1,6))
                freq=sum(sum(x[k]==v[k]for x in prior)for k in range(6))
                return cov,pairs,-freq
            eligible=[v for v in pool if challenge!="phase_fit"or tag!="fit"or v[0]==0]
            z=max(eligible,key=score);pool.remove(z);prior.append(z)
            a=Address(z,splitpart,f"biased-{tag}-"+"".join(map(str,z)));part.append(author(w,a,DOMAINS[i],"structured"))
    def make(s,part,tag):
        k="A"if slot(s.cell)==i else MAPS[0][slot(s.cell)];m=ma if k=="A"else mb if k=="B"else w.oracle_matrices
        return authored(w,s,m,"random"if k=="random"else"related",part,tag)
    f=[make(s,"fit","train")for s in f];c=[make(s,"validate","train")for s in c];guard=[make(s,"validate","guard")for s in guard];held=[make(s,"validate","held")for s in h]
    # Independent reserve candidate addresses from ALL unused scope cells,
    # including both missing and already-supported design directions;
    # partition before labels, no held address included. Model selector
    # sees only these coordinates; packets are authored only when chosen.
    used={s.cell for s in f+c+guard+held};unused=[tuple(map(int,z))for z in ALL if slot(z)==i and tuple(z)not in used]
    rng=np.random.default_rng(seed+9871);unused=[unused[int(j)]for j in rng.permutation(len(unused))]
    reserves=[]
    for z,part,tag in zip((unused[::3],unused[1::3],unused[2::3]),("fit","validate","validate"),("fit","cal","guard")):
        rr=[]
        for cell in z:
            address=Address(cell,part,"span-reserve-"+tag+"-"+"".join(map(str,cell)))
            s=author(w,address,DOMAINS[i],"structured");rr.append(make(s,part,"span-"+tag))
        reserves.append(rr)
    reserve_fit,reserve_cal,reserve_guard=reserves;full=f+c+guard+held+reserve_fit+reserve_cal+reserve_guard
    assert len({s.cell for s in full})==len(full)
    t=perf_counter();o=KnowledgeBody(f"biased-target-{seed}",[i for s in f+c+reserve_fit+reserve_cal for i in s.ids],SCHEMA,deep_limit=2048)
    w.install(o,f,(0,1,2),f"w{seed}-fit");w.install(o,c,(0,1,2),f"w{seed}-cal");PersistentAtlas.attach(o);g=TapeGate(o);build_ms=(perf_counter()-t)*1000
    t=perf_counter();q=KnowledgeBody(f"biased-guard-{seed}",[i for s in guard+reserve_guard for i in s.ids],SCHEMA,deep_limit=2048)
    w.install(q,guard,(0,1,2),f"w{seed}-guard-cal");PersistentAtlas.attach(q);gg=TapeGate(q);guard_ms=(perf_counter()-t)*1000
    w.prefix=KnowledgeBody(f"biased-prefix-{seed}",[i for s in held for i in s.ids],SCHEMA,deep_limit=2048)
    w.truth=KnowledgeBody(f"biased-truth-{seed}",[i for s in held for i in s.ids],SCHEMA,deep_limit=2048)
    w.install(w.prefix,held,(0,1),f"w{seed}-held-prefix");w.install(w.truth,held,(2,),f"w{seed}-held-truth");w.held=held
    return BiasedBundle(w,g,f,c,held,gg,guard,build_ms,guard_ms,tuple(sorted(g.tape._groups)),reserve_fit,reserve_cal,reserve_guard)
