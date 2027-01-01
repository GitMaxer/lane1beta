"""Independent actual source worlds; shared structural family is fixture
ground truth, never delivered to fit/select. Unique source entities/groups.
"""
from dataclasses import dataclass,replace
from hashlib import sha256
from itertools import combinations
from time import perf_counter
import numpy as np
from ..hkb.body import KnowledgeBody
from ..purple_hkb_deep_law_jan01.histories import World,SCHEMA
from ..purple_hkb_fast_tape_jan01.gate import TapeGate
from ..purple_hkb_persistent_atlas_jan01.atlas import PersistentAtlas
from ..purple_hkb_packed_domains_jan01.domains import DOMAINS

def family(seed):return World(seed).oracle_matrices
def variant(w,shared,mode):
    if mode=="related":
        m=list(shared);m[1]=w.oracle_matrices[1];return tuple(m)
    return w.oracle_matrices
def alpha(w,cell,matrices,mode):
    if mode=="random":
        b=int.from_bytes(sha256(str((w.seed,cell,"transfer-negative")).encode()).digest()[:8],"big")
        return .1+.8*b/(2**64-1)
    z=np.array([1.,0.])
    for i,j in enumerate(cell):z=z@matrices[i][j]
    return .5+.4*z[0]
def authored(w,s,matrices,mode,part=None,tagtype="train"):
    tag=f"w{w.seed}-{tagtype}-{s.tag}";a=alpha(w,s.cell,matrices,mode);p=np.asarray(s.states[2][8]);q=dict(s.states[3])
    q[8]=tuple(map(float,(1-a)*p+a*np.roll(p,1)))
    return replace(s,tag=tag,ids=tuple(f"{tag}-{j}"for j in range(4)),partition=part or s.partition,states=s.states[:3]+(q,))
def metadata_choose(seed,pool,counts):
    """Fixed per-domain counts, metadata-only support selection; no labels."""
    rng=np.random.default_rng(seed+91003);out=[[]for _ in counts]
    for b in DOMAINS:
        candidates=[(i,s.cell)for i,s in enumerate(pool)if b.contains(s.cell)]
        candidates=[candidates[int(i)]for i in rng.permutation(len(candidates))]
        require_count=sum(counts)
        assert len(candidates)>=require_count,(seed,len(candidates),require_count)
        for k,n in enumerate(counts):
            selected=[];coords=[]
            for _ in range(n):
                def score(s):
                    v=s[1]
                    missing=sum(not any(x[i]==v[i]for x in coords)for i in range(len(v)))
                    pairs=sum(not any(x[i]==v[i]and x[j]==v[j]for x in coords)for i,j in combinations(range(len(v)),2))
                    freq=sum(sum(x[i]==v[i]for x in coords)for i in range(len(v)))
                    return missing,pairs,-freq
                s=max(candidates,key=score);candidates.remove(s);selected.append(s[0]);coords.append(s[1])
            out[k]+=[pool[i]for i in selected]
    flat=[s.cell for rows in out for s in rows];assert len(flat)==len(set(flat))
    return out
@dataclass(slots=True)
class Bundle:
    w:object
    gate:object
    fit:list
    cal:list
    held:list
    guard:object
    guard_samples:list
    build_ms:float
    guard_build_ms:float
    groups:tuple
def build(seed,shared,mode,kind):
    w=World(seed);m=variant(w,shared,mode)
    if kind=="anchor":f,c=w.fit,w.cal;guard=[]
    elif kind=="validation":f,c=metadata_choose(seed,w.fit+w.cal,(32,16));guard=[]
    else:f,c,guard=metadata_choose(seed,w.fit+w.cal,(8,16,16))
    f=[authored(w,s,m,mode,"fit")for s in f];c=[authored(w,s,m,mode,"validate")for s in c]
    guard=[authored(w,s,m,mode,"validate","guard")for s in guard]
    held=[authored(w,s,m,mode,"validate","held")for s in w.held]
    assert not {s.cell for s in f+c+guard}&{s.cell for s in held}
    o=KnowledgeBody(f"transfer-fit-{seed}",[i for s in f+c for i in s.ids],SCHEMA,deep_limit=2048)
    t=perf_counter();w.install(o,f,(0,1,2),f"w{seed}-fit");w.install(o,c,(0,1,2),f"w{seed}-cal")
    PersistentAtlas.attach(o);g=TapeGate(o);build_ms=(perf_counter()-t)*1000
    gg=None;guard_ms=0.
    if guard:
        q=KnowledgeBody(f"transfer-guard-{seed}",[i for s in guard for i in s.ids],SCHEMA,deep_limit=2048)
        t=perf_counter();w.install(q,guard,(0,1,2),f"w{seed}-guard-cal");PersistentAtlas.attach(q);gg=TapeGate(q);guard_ms=(perf_counter()-t)*1000
    if kind=="target":
        w.prefix=KnowledgeBody(f"transfer-prefix-{seed}",[i for s in held for i in s.ids],SCHEMA,deep_limit=2048)
        w.truth=KnowledgeBody(f"transfer-truth-{seed}",[i for s in held for i in s.ids],SCHEMA,deep_limit=2048)
        w.install(w.prefix,held,(0,1),f"w{seed}-held-prefix");w.install(w.truth,held,(2,),f"w{seed}-held-truth");w.held=held
    return Bundle(w,g,f,c,held,gg,guard,build_ms,guard_ms,tuple(sorted(g.tape._groups)))
