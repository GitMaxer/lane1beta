"""Mixed target: distinct source families in fixed categorical domains.
Structure synthetic; actual source evidence independent, no held tuning.
"""
from dataclasses import replace
from time import perf_counter
import numpy as np
from ..hkb.body import KnowledgeBody
from ..purple_hkb_deep_law_jan01.histories import World,SCHEMA
from ..purple_hkb_transfer_prior_jan01.fixture import Bundle,authored,variant,metadata_choose
from ..purple_hkb_packed_domains_jan01.domains import DOMAINS,slot
from ..purple_hkb_fast_tape_jan01.gate import TapeGate
from ..purple_hkb_persistent_atlas_jan01.atlas import PersistentAtlas
MAPS=(("A","B","A","random","B","A","unrelated","B"),
      ("B","A","random","B","A","unrelated","B","A"),
      ("A","random","B","A","unrelated","B","A","B"))
def build_mixed(seed,fa,fb,mapping,underpowered=False):
    w=World(seed);ma=variant(w,fa,"related");mb=variant(w,fb,"related")
    f,c,guard=metadata_choose(seed,w.fit+w.cal,(8,16,16))
    # Additional preregistered challenge: remove 8 guard cal examples
    # from one structured domain and allocate them to another domain
    # using only cell metadata, preserving total guard budget.
    if underpowered:
        i=next(i for i,v in enumerate(mapping)if v=="A");j=next(i for i,v in enumerate(mapping)if v=="B")
        removed=[s for s in guard if slot(s.cell)==i][:8];rm={s.cell for s in removed};used={s.cell for s in f+c+guard+w.held}
        spare=[s for s in w.fit+w.cal if slot(s.cell)==j and s.cell not in used]
        assert len(spare)>=8
        guard=[s for s in guard if s.cell not in rm]+spare[:8]
    def make(s,part,tag):
        mode=mapping[slot(s.cell)];m=ma if mode=="A"else mb if mode=="B"else w.oracle_matrices
        return authored(w,s,m,"random"if mode=="random"else"related",part,tag)
    f=[make(s,"fit","train")for s in f];c=[make(s,"validate","train")for s in c];guard=[make(s,"validate","guard")for s in guard];held=[make(s,"validate","held")for s in w.held]
    assert len({s.cell for s in f+c+guard+held})==len(f+c+guard+held)
    t=perf_counter();o=KnowledgeBody(f"mixed-target-{seed}",[i for s in f+c for i in s.ids],SCHEMA,deep_limit=2048)
    w.install(o,f,(0,1,2),f"w{seed}-fit");w.install(o,c,(0,1,2),f"w{seed}-cal");PersistentAtlas.attach(o);g=TapeGate(o);build_ms=(perf_counter()-t)*1000
    t=perf_counter();q=KnowledgeBody(f"mixed-guard-{seed}",[i for s in guard for i in s.ids],SCHEMA,deep_limit=2048)
    w.install(q,guard,(0,1,2),f"w{seed}-guard-cal");PersistentAtlas.attach(q);gg=TapeGate(q);guard_ms=(perf_counter()-t)*1000
    w.prefix=KnowledgeBody(f"mixed-prefix-{seed}",[i for s in held for i in s.ids],SCHEMA,deep_limit=2048)
    w.truth=KnowledgeBody(f"mixed-truth-{seed}",[i for s in held for i in s.ids],SCHEMA,deep_limit=2048)
    w.install(w.prefix,held,(0,1),f"w{seed}-held-prefix");w.install(w.truth,held,(2,),f"w{seed}-held-truth");w.held=held
    return Bundle(w,g,f,c,held,gg,guard,build_ms,guard_ms,tuple(sorted(g.tape._groups)))
